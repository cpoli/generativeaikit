r"""
Separating prefill from decode (2024)
=====================================

A request has two phases. *Prefill* processes the prompt in one pass and is limited by
arithmetic; *decode* writes one token per step and is limited by memory. Users notice them
separately, as the time to first token (TTFT) and the time per output token (TPOT). On a shared
machine a long prompt stops every answer being written. Splitwise (Patel et al.) and DistServe
(Zhong et al.) run the phases on different machines and send the keys and values across.

DistServe's measure is the *goodput*, the highest request rate at which enough requests meet both
limits:

.. math::

   \text{goodput} = \max\{\lambda : \Pr[\mathrm{TTFT} \le a,\ \mathrm{TPOT} \le b] \ge 90\%\} .

Simulate four machines, shared or split, on the same requests.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import efficiency as ef
from generativeaikit.efficiency.visualizers import plots

TTFT, TPOT, WORKERS = 400.0, 30.0, 4
layouts = {"shared": 0, "1 prefill + 3 decode": 1, "2 prefill + 2 decode": 2}


def serve(rate: float, prefill_workers: int) -> ef.PhaseResult:
    """Latencies at ``rate`` requests per second; the simulator counts in milliseconds."""
    trace = ef.request_trace(600, seed=0, rate=rate / 1000, prompt=(200, 2000), output=(50, 250))
    return ef.simulate_phases(trace, WORKERS, prefill_workers)


# %%
# Requests within both limits
# ---------------------------

rates = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20]
met = {name: [serve(r, p).attainment(TTFT, TPOT) for r in rates] for name, p in layouts.items()}
print("requests per second  " + "  ".join(f"{name:>20s}" for name in layouts))
for i, rate in enumerate(rates):
    print(f"{rate:19d}  " + "  ".join(f"{met[name][i]:20.2f}" for name in layouts))


def goodput(attainment: list[float]) -> int:
    """Highest rate up to which at least 90% of the requests meet both limits."""
    good = 0
    for rate, share in zip(rates, attainment, strict=True):
        if share < 0.9:
            break
        good = rate
    return good


good = {name: goodput(curve) for name, curve in met.items()}
print("goodput:", good)
assert good["2 prefill + 2 decode"] >= 1.5 * good["shared"]
assert good["1 prefill + 3 decode"] < good["shared"]

# %%
# An even split serves far more requests within the limits. The wrong split is worse than sharing:
# one machine cannot process all the prompts, and they queue. This is why both papers choose
# the numbers of machines from the workload. DistServe reports up to 7.4 times more requests, or
# limits 12.6 times tighter, than systems that share.
#
# The interference itself
# -----------------------

busy = {name: serve(10, p) for name, p in layouts.items()}
for name, r in busy.items():
    print(
        f"{name:20s} 90th percentile: TTFT {np.percentile(r.ttft, 90):6.0f} ms,"
        f" TPOT {np.percentile(r.tpot, 90):5.1f} ms"
    )
even = busy["2 prefill + 2 decode"]
assert np.percentile(busy["shared"].tpot, 90) > TPOT > even.tpot.max()

# %%
# An independent check
# --------------------
# A request alone on the cluster waits for nobody. By hand: a prompt of 1000 tokens takes
# 1000 x 0.1 ms, each of the 99 later tokens 20 + 0.2 ms, and a split adds the transfer of 1000
# tokens at 0.01 ms, spread over the 99.

alone = ef.Requests(arrival=np.array([0]), prompt=np.array([1000]), output=np.array([100]))
for split, tpot in ((0, 20.2), (2, 20.2 + 10 / 99)):
    r = ef.simulate_phases(alone, WORKERS, split)
    assert np.isclose(r.ttft[0], 100.0, rtol=1e-6) and np.isclose(r.tpot[0], tpot, rtol=1e-6)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
plots.plot_sweep(
    rates,
    met,
    baseline=0.9,
    xlabel="requests per second",
    ylabel="requests within both limits",
    ax=ax1,
)
ax1.set_title("Attainment against load (dashed: 90%)")
for name, r in busy.items():
    ax2.plot(np.sort(r.tpot), np.arange(1, 601) / 600, label=name)
ax2.axvline(TPOT, color="0.5", linestyle="--", label="limit")
ax2.set_xlabel("time per output token (ms)")
ax2.set_ylabel("share of requests")
ax2.legend()
ax2.set_title("Interference at 10 requests per second")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# A machine processes a prompt token in 0.1 ms, and decodes up to 50 sequences at once, at
# 30 ms per step. With prompts of 1100 tokens and answers of 150, how many prefill machines are
# needed per decode machine? And with prompts of 4400 tokens?
#
# A worked solution is in :doc:`/exercises/efficiency`.
