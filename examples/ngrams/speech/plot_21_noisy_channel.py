r"""
Jelinek's noisy channel (1976)
==============================

Why build a language model? At IBM, Jelinek's group treated speech recognition as
decoding: a speaker sends words :math:`w` through a noisy channel, the
recognizer receives a signal :math:`x`, and Bayes' rule gives the best guess,

.. math::

   \hat w = \arg\max_w \underbrace{P(w)}_{\text{language model}}
   \ \underbrace{P(x \mid w)}_{\text{channel}}.

The n-gram model is the prior. This example keeps the decoder and replaces the
microphone by a bad typist, the channel that Kernighan, Church and Gale used for
spelling correction in 1990.
"""

import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.ngrams.utils import text

ng = generativeaikit.ngrams
words = text.words(generativeaikit.datasets.shakespeare("train"))
vocab = text.build_vocabulary(words, min_count=2)
train = vocab.encode(words)
val = vocab.encode(text.words(generativeaikit.datasets.shakespeare("val")))
V = len(vocab)

# %%
# A noisy line
# ------------
# Each letter is replaced with probability 0.3. For each received word, the
# channel scores the vocabulary words of the same length by how many letters
# would have had to change.

sent = text.words(generativeaikit.datasets.shakespeare("val"))[2000:3000]
received = ng.garble(sent, 0.3, seed=1)
print("sent:    ", " ".join(sent[40:54]))
print("received:", " ".join(received[40:54]))
ids, scores = ng.spelling_candidates(received[41], vocab.tokens, 0.3, max_candidates=5)
for i, s in zip(ids, scores, strict=True):
    print(f"  P({received[41]} | {vocab.tokens[i]}) = {np.exp(s):.1e}")

# %%
# Decoding
# --------
# The channel alone often cannot choose between words that are equally many
# letters away. A bigram model can, and Viterbi's algorithm finds the best whole
# sentence, not the best word at each place.

unigram, bigram = ng.witten_bell(train, V, 1), ng.kneser_ney(train, V, 2)


def accuracy(path):
    return np.mean([vocab.tokens[i] == w for i, w in zip(path, sent, strict=True)])


rates = (0.1, 0.2, 0.3, 0.4)
result = {"as received": [], "channel only": [], "+ unigram": [], "+ bigram": []}
for rate in rates:
    got = ng.garble(sent, rate, seed=1)
    cands = [ng.spelling_candidates(g, vocab.tokens, rate) for g in got]
    result["as received"].append(np.mean([g == w for g, w in zip(got, sent, strict=True)]))
    result["channel only"].append(accuracy(ng.noisy_channel_decode(cands, unigram, 0.0)))
    result["+ unigram"].append(accuracy(ng.noisy_channel_decode(cands, unigram)))
    path = ng.noisy_channel_decode(cands, bigram)
    result["+ bigram"].append(accuracy(path))
    if rate == 0.3:
        print("decoded: ", " ".join(vocab.tokens[i] for i in path[40:54]))
for name, acc in result.items():
    print(f"{name:>12}: " + "  ".join(f"{a:.3f}" for a in acc))
known = np.mean([w in set(vocab.tokens) for w in sent])
print(f"share of words in the vocabulary, the ceiling: {known:.3f}")
at = rates.index(0.3)
assert result["+ bigram"][at] > result["as received"][at] + 0.3
assert result["+ bigram"][at] > result["channel only"][at] + 0.03

fig, ax = plt.subplots(figsize=(6.5, 4))
for (name, acc), c in zip(result.items(), ("0.6", "C0", "C1", "C3"), strict=True):
    ax.plot(rates, acc, "o-", color=c, label=name)
ax.axhline(known, color="0.4", ls=":", label="words in the vocabulary")
ax.set_xlabel("chance that a letter is wrong")
ax.set_ylabel("share of words right")
ax.set_xticks(rates)
ax.set_ylim(0, 1)
ax.set_title("The worse the channel, the more the language model adds")
ax.legend(fontsize=8)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Speech recognizers raise the language model to a power :math:`\alpha`, because
# the channel model is never quite right. Here it is exactly right. Sweep
# ``lm_weight``: is 1 the best value?
#
# A worked solution is in :doc:`/exercises/ngrams`.
