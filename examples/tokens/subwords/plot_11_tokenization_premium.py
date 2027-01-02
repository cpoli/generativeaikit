r"""
The tokenization premium of languages (2023)
============================================

A service that charges per token, and a context window counted in tokens,
treat languages unequally. Aleksandar Petrov and colleagues translated the
same text into many languages and measured the ratio

.. math::

   \text{premium}(\ell) =
   \frac{\#\text{tokens in language } \ell}{\#\text{tokens in the reference}},

finding differences of up to 15 times. Even byte-level tokenizers are not
neutral, because UTF-8 spends one byte on a Latin letter and three on a
Devanagari or Japanese character.

Tokenize the first article of the Universal Declaration of Human Rights with
a byte-level BPE trained on English only, and with plain bytes.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

tk = generativeaikit.tokens
texts = {
    "English": "All human beings are born free and equal in dignity and rights. They are endowed "
    "with reason and conscience and should act towards one another in a spirit of brotherhood.",
    "Spanish": "Todos los seres humanos nacen libres e iguales en dignidad y derechos y, dotados "
    "como están de razón y conciencia, deben comportarse fraternalmente los unos con los otros.",
    "French": "Tous les êtres humains naissent libres et égaux en dignité et en droits. Ils sont "
    "doués de raison et de conscience et doivent agir les uns envers les autres dans un esprit "
    "de fraternité.",
    "German": "Alle Menschen sind frei und gleich an Würde und Rechten geboren. Sie sind mit "
    "Vernunft und Gewissen begabt und sollen einander im Geist der Brüderlichkeit begegnen.",
    "Russian": "Все люди рождаются свободными и равными в своем достоинстве и правах. Они "
    "наделены разумом и совестью и должны поступать в отношении друг друга в духе братства.",
    "Hindi": "सभी मनुष्यों को गौरव और अधिकारों के मामले में जन्मजात स्वतन्त्रता और समानता प्राप्त है। "
    "उन्हें बुद्धि और अन्तरात्मा की देन प्राप्त है और परस्पर उन्हें "
    "भाईचारे के भाव से बर्ताव करना चाहिए।",
    "Japanese": "すべての人間は、生まれながらにして自由であり、"
    "かつ、尊厳と権利とについて平等である。"
    "人間は、理性と良心とを授けられており、互いに同胞の精神をもって行動しなければならない。",
}

# %%
# The same sentence, seven prices
# -------------------------------

bpe = tk.train_byte_bpe(generativeaikit.datasets.shakespeare()[:200_000], 1000)
premium = {
    "English BPE": tk.tokenization_premium(bpe, texts, "English"),
    "bytes": tk.tokenization_premium(tk.ByteTokenizer(), texts, "English"),
}
for name in texts:
    print(f"{name:9s}", "  ".join(f"{k} {v[name]:.2f}" for k, v in premium.items()))
assert all(bpe.decode(bpe.encode(t)) == t for t in texts.values())
assert max(premium["English BPE"], key=premium["English BPE"].get) == "Hindi"
assert premium["English BPE"]["Hindi"] > 5
assert all(premium["English BPE"][k] > premium["bytes"][k] for k in texts if k != "English")

fig, ax = plt.subplots(figsize=(7, 3.8))
y = np.arange(len(texts))
ax.barh(y - 0.2, list(premium["English BPE"].values()), 0.38, color="#2563eb", label="English BPE")
ax.barh(y + 0.2, list(premium["bytes"].values()), 0.38, color="#94a3b8", label="bytes")
ax.axvline(1, color="#dc2626", lw=1)
ax.set_yticks(y, list(texts))
ax.invert_yaxis()
ax.set(xlabel="tokens relative to English", title="One sentence, seven languages")
ax.legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Add the Russian article to the training text, repeated 200 times. What
# happens to the premiums of Russian and of Hindi?
#
# A worked solution is in :doc:`/exercises/tokens`.
