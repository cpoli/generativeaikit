r"""
Orca: continuous batching (2022)
================================

Serving systems used to batch *requests*: the batch ran until its longest answer was done.
Short answers waited for long ones, their places in the batch did no work, and new requests
waited for the whole batch. Yu et al. made the scheduler run after every *iteration*: a
finished request leaves at once and a waiting one takes its place.

With output lengths :math:`o_1, \dots, o_n` in a batch of :math:`n`, static batching does
useful work in only the fraction

.. math::

   \frac{\sum_i o_i}{n \max_i o_i} = \frac{\operatorname{mean}(o)}{\max(o)}

of its slots. Simulate both schedulers on the same requests and the same memory.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import efficiency as ef
from generativeaikit.efficiency.visualizers import plots

capacity = 4096


def serve(rate: float, batching: str) -> tuple[ef.ServingResult, float]:
    """The simulation, and the mean number of steps from arrival to answer."""
    trace = ef.request_trace(200, seed=0, rate=rate, prompt=(8, 64), output=(8, 128))
    r = ef.simulate_serving(trace, capacity, "contiguous", batching=batching)
    return r, float(np.mean(r.finished - trace.arrival))


# %%
# Latency against load
# --------------------
# Arrivals per step from a light load to an overload. Both schedulers reserve the same slots
# per request, so the only difference is when requests join and leave.

rates = [0.1, 0.2, 0.3, 0.5, 1.0, 2.0]
latency: dict[str, list[float]] = {"static": [], "continuous": []}
tokens: dict[str, list[float]] = {"static": [], "continuous": []}
for rate in rates:
    for name in latency:
        r, wait = serve(rate, name)
        latency[name].append(wait)
        tokens[name].append(r.throughput)
    print(
        f"rate {rate:3.1f}: latency {latency['static'][-1]:5.0f}"
        f" -> {latency['continuous'][-1]:4.0f}"
        f" steps, tokens per step {tokens['static'][-1]:4.1f} -> {tokens['continuous'][-1]:4.1f}"
    )
assert np.all(np.array(latency["static"]) > 2 * np.array(latency["continuous"]))
assert tokens["continuous"][-1] > 1.7 * tokens["static"][-1]  # under overload

# %%
# An independent check
# --------------------
# If all the requests are there at the start, static batching can be computed by hand: cut the
# queue into groups of :math:`n`, and each group takes as long as its longest answer.

trace = ef.request_trace(200, seed=0, rate=1e9, prompt=(8, 64), output=(8, 128))
assert trace.arrival.max() == 0
n = capacity // int((trace.prompt + trace.output).max())
groups = [trace.output[i : i + n] for i in range(0, 200, n)]
steps = sum(int(g.max()) for g in groups)
static = ef.simulate_serving(trace, capacity, "contiguous", batching="static")
print(f"batches of {n}: {steps} steps by hand, {len(static.running)} simulated")
assert len(static.running) == steps
assert np.isclose(static.throughput, trace.output.sum() / steps)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
busy = {name: serve(2.0, name)[0].running for name in latency}
plots.plot_curves(busy, smooth=1, ax=ax1)
ax1.axhline(n, color="0.5", linestyle="--", label="places in the batch")
ax1.set_ylim(0, 29)
ax1.legend(loc="upper center", ncols=3)
ax1.set_ylabel("requests decoding a token")
ax1.set_title("Overload: static batches drain before they refill")
plots.plot_sweep(rates, latency, xlabel="arrivals per step", ylabel="mean latency (steps)", ax=ax2)
ax2.set_xscale("log")
ax2.set_title("Latency against load")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Output lengths are uniform on 8 to 128. What fraction of the slots does static batching
# waste on average in batches of 1, 2, 4, 8, 16 and 32, and what is the limit?
#
# A worked solution is in :doc:`/exercises/efficiency`.
