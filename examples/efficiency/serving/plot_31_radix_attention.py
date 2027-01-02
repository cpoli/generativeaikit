r"""
RadixAttention (2023)
=====================

Requests to a language model often begin alike: the same system prompt, the same few-shot
examples, the same conversation so far. The keys and values of a token depend only on the tokens
before it, so a shared beginning needs to be computed once. Zheng et al. keep the cache after a
request ends, in a radix tree of token sequences, and evict the least recently used leaf when
memory runs out. The saving is the *hit rate*,

.. math::

   h = \frac{\text{prompt tokens found in the cache}}{\text{prompt tokens}}
   \le 1 - \frac{\text{distinct prefixes}}{\text{prompt tokens}} .

The order of service matters as well. They prove that visiting the tree depth first reaches the
bound when the cache holds the longest request, and that serving the longest cached prefix first
is such a visit.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import efficiency as ef
from generativeaikit import neural as nn
from generativeaikit.efficiency.visualizers import plots

# %%
# A shared workload
# -----------------
# Four system prompts of 200 tokens, four sets of examples of 100 tokens under each, and eight
# questions of 20 tokens under each set, arriving in random order.

rng = np.random.default_rng(0)


def text(n: int) -> tuple[int, ...]:
    """Random token ids."""
    return tuple(rng.integers(0, 1000, n).tolist())


requests = []
for _ in range(4):
    system = text(200)
    for _ in range(4):
        examples = text(100)
        requests += [system + examples + text(20) for _ in range(8)]
requests = [requests[i] for i in rng.permutation(len(requests))]
total = sum(map(len, requests))
distinct = len({r[:n] for r in requests for n in range(1, len(r) + 1)})
best = 1 - distinct / total
print(f"{len(requests)} requests, {total} tokens, {distinct} distinct: at most {best:.1%} cached")

# %%
# Order of service and size of the cache
# --------------------------------------

capacities = [320, 400, 600, 800, 1600, 2400, 3200, 5000]
hit = {
    "first come, first served": [ef.prefix_hit_rate(requests, c) for c in capacities],
    "longest cached prefix": [
        ef.prefix_hit_rate(requests, c, order="longest-prefix") for c in capacities
    ],
}
for c, a, b in zip(capacities, *hit.values(), strict=True):
    print(f"cache of {c:4d} tokens: first come {a:.3f}, longest prefix {b:.3f}")
assert np.allclose(hit["longest cached prefix"], best, rtol=1e-6)
assert hit["first come, first served"][0] < 0.25

# %%
# With the right order a cache of one request's length is enough. In order of arrival, the cache
# must hold almost the whole tree before it does as well. The price is fairness: a request with an
# unpopular prefix can wait for a long time.
#
# An independent check
# --------------------
# Sorting the requests puts equal prefixes side by side, which is a depth-first visit, so it must
# reach the bound too. The distinct prefixes were counted by listing them; by hand there are
# 4 x 200 + 16 x 100 + 128 x 20, less the few questions that happen to start with the same token.

assert np.isclose(distinct, 4 * 200 + 16 * 100 + 128 * 20, rtol=1e-2)
assert np.isclose(ef.prefix_hit_rate(sorted(requests), 320), best, rtol=1e-6)

# %%
# The cached keys and values are also the right ones. Process one prompt with the TinyGPT, keep
# the first 20 tokens' keys and values, and continue with a different ending:

model, val = ef.load_gpt(), ef.corpus("val")
first, second = val[:30], np.concatenate([val[:20], val[500:510]])
with nn.no_grad():
    cache = model.new_cache()
    model(first[None], cache)
    for layer in cache:
        layer.k, layer.v = layer.k[:, :, :20], layer.v[:, :, :20]
    reused = model(second[None, 20:], cache).data
    scratch = model(second[None]).data[:, 20:]
print(f"largest difference {np.abs(reused - scratch).max():.1e}, 10 tokens computed, not 30")
assert np.allclose(reused, scratch, rtol=1e-6, atol=1e-9)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
plots.plot_sweep(
    capacities, hit, baseline=best, xlabel="cache size (tokens)", ylabel="hit rate", ax=ax1
)
ax1.set_xscale("log")
ax1.set_xticks([400, 800, 1600, 3200], ["400", "800", "1600", "3200"])
ax1.minorticks_off()
ax1.set_ylim(0, 1)
ax1.set_title("Prompt tokens found in the cache")
work = {"no cache": float(total)}
work |= {name.split(",")[0]: total * (1 - h[2]) for name, h in hit.items()}
plots.plot_bars(
    work, baseline=distinct, ylabel="tokens computed", highlight="longest cached prefix", ax=ax2
)
ax2.set_title("Prefill work with a cache of 600 tokens")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# A chat of :math:`n` turns sends the whole conversation again at each turn, and every turn adds
# :math:`m` tokens. What is the best hit rate? How does the number of computed tokens grow with
# :math:`n`, with and without the cache?
#
# A worked solution is in :doc:`/exercises/efficiency`.
