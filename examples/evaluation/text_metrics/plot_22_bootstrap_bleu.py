r"""
Bootstrap significance tests (2004)
===================================

System A scores 0.45 BLEU and system B 0.42. Would A win again on another test set? BLEU is
one number for a whole corpus, not an average over sentences, so the textbook t-test does
not apply. Philipp Koehn borrowed Efron's bootstrap. Draw sentences from the test set *with
replacement* until there is a new one of the same size, score both systems on it, and
repeat a thousand times. If A wins on 95% of these test sets, call the difference
significant.

This is fast because corpus BLEU depends on the sentences only through sums of counts.
Counting happens once and each new test set is a weighted sum. The two "translation
systems" below are Shakespeare lines with random words replaced.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.evaluation.utils import words

ev = generativeaikit.evaluation

# %%
# Two systems, one slightly better
# --------------------------------
val = generativeaikit.datasets.shakespeare("val")
references = [words(line) for line in val.split("\n") if len(words(line)) >= 6]


def statistics(rate, seed, n):
    return ev.bleu_statistics(ev.corrupt_sentences(references[:n], rate, seed), references[:n])


sizes = [30, 100, 300, 1000]
tests = []
for n in sizes:
    a, b = statistics(0.18, 1, n), statistics(0.21, 2, n)
    tests.append(ev.paired_bootstrap(a, b, ev.bleu_from_statistics, samples=2000, seed=0))
    t = tests[-1]
    low, high = t.interval
    print(f"{n:5} sentences: A - B = {t.difference:+.3f} [{low:+.3f}, {high:+.3f}], ", end="")
    print(f"A wins {t.win_rate:.1%}")
assert tests[-1].interval[0] > 0 > tests[0].interval[0]

# %%
# With 1000 sentences the interval stays clear of zero. With 30 it does not, although the
# systems are the same: a small test set cannot settle a small difference.
#
# An independent check: two equal systems
# ---------------------------------------
# If the test is honest, equal systems should be declared different about 5% of the time.
false_alarms = np.mean(
    [
        not low <= 0 <= high
        for low, high in (
            ev.paired_bootstrap(
                statistics(0.2, 2 * i + 10, 100),
                statistics(0.2, 2 * i + 11, 100),
                ev.bleu_from_statistics,
                samples=400,
                seed=i,
            ).interval
            for i in range(300)
        )
    ]
)
print(f"equal systems called different: {false_alarms:.1%}")
assert 0.01 < false_alarms < 0.12

# %%
# The summed counts give the same BLEU as scoring the corpus directly.
candidates = ev.corrupt_sentences(references[:300], 0.2, seed=5)
direct = ev.bleu(candidates, [[r] for r in references[:300]]).score
summed = ev.bleu_from_statistics(ev.bleu_statistics(candidates, references[:300]).sum(0))
assert np.isclose(summed, direct, rtol=1e-6)

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
for n, t in zip(sizes[1:], tests[1:], strict=True):
    axes[0].hist(t.differences, bins=40, density=True, alpha=0.6, label=f"{n} sentences")
axes[0].axvline(0, color="0.3", ls="--")
axes[0].set(xlabel="BLEU of A minus BLEU of B", ylabel="density")
axes[0].legend()
middle = np.array([t.difference for t in tests])
bounds = np.array([t.interval for t in tests])
errors = np.abs(bounds - middle[:, None]).T
axes[1].errorbar(sizes, middle, yerr=errors, fmt="o", capsize=4)
axes[1].axhline(0, color="0.3", ls="--")
axes[1].set(xscale="log", xlabel="test sentences", ylabel="difference with 95% interval")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# The interval shrinks as the test set grows. From the 300-sentence run, predict how many
# sentences are needed to detect a difference of 0.02, and explain the rule you used.
#
# A worked solution is in :doc:`/exercises/evaluation`.
