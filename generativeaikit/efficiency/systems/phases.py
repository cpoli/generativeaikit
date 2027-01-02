"""Serving with prefill and decode on the same machines, or on separate ones."""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit.efficiency.core.base import PhaseResult, Requests

__all__ = ["simulate_phases"]


def simulate_phases(
    trace: Requests,
    workers: int = 2,
    prefill_workers: int = 0,
    prefill_time: float = 0.1,
    decode_time: float = 20.0,
    sequence_time: float = 0.2,
    transfer_time: float = 0.01,
) -> PhaseResult:
    """Latency of a small cluster that mixes or separates prefill and decode.

    A request first has its prompt processed in one pass (prefill), which gives its first
    token, then one token per step (decode). With ``prefill_workers=0`` every worker does
    both and lets a waiting prompt go first, so the sequences being decoded on that worker
    wait. Otherwise the first ``prefill_workers`` only prefill, and hand the keys and values
    over to the others, which only decode. Requests are dealt to workers in turn. Times are in
    milliseconds, and so are the arrivals of ``trace``.

    Parameters
    ----------
    trace : Requests
        Arrival times and prompt and output lengths, from :func:`request_trace`.
    workers : int
        Machines in total.
    prefill_workers : int
        Machines that only prefill, fewer than ``workers``; 0 mixes the phases.
    prefill_time : float
        Time to prefill one prompt token.
    decode_time : float
        Time of a decoding step, whatever its batch.
    sequence_time : float
        Extra time of a decoding step per sequence in the batch.
    transfer_time : float
        Time to move the keys and values of one prompt token between machines.

    Returns
    -------
    PhaseResult
        Time to first token and time per output token of each request.

    References
    ----------
    Zhong et al., *DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large
    Language Model Serving*, OSDI 2024; Patel et al., *Splitwise: Efficient Generative LLM
    Inference Using Phase Splitting*, ISCA 2024.

    Examples
    --------
    >>> from generativeaikit import efficiency as ef
    >>> trace = ef.request_trace(200, rate=0.01, prompt=(100, 1000), output=(50, 150))
    >>> mixed = ef.simulate_phases(trace)
    >>> split = ef.simulate_phases(trace, prefill_workers=1)
    >>> bool(split.tpot.max() < mixed.tpot.max())
    True
    """
    _validation.integer(workers, "workers", minimum=1)
    _validation.integer(prefill_workers, "prefill_workers", minimum=0)
    if prefill_workers >= workers:
        raise ValueError(f"prefill_workers must be below workers = {workers}")
    for value, name in [(prefill_time, "prefill_time"), (decode_time, "decode_time")]:
        _validation.positive(value, name)
    if sequence_time < 0 or transfer_time < 0:
        raise ValueError("sequence_time and transfer_time must be non-negative")
    n = trace.n
    arrival = trace.arrival.astype(float)
    prefill = prefill_time * trace.prompt
    first, last = np.zeros(n), np.zeros(n)

    if prefill_workers:
        for w in range(prefill_workers):
            clock = 0.0
            for i in range(w, n, prefill_workers):
                clock = max(clock, arrival[i]) + prefill[i]
                first[i] = clock
        arrival = first + transfer_time * trace.prompt
        prefill = np.zeros(n)
    machines = workers - prefill_workers
    for w in range(machines):
        mine = np.arange(w, n, machines)
        waiting = list(mine[np.argsort(arrival[mine], kind="stable")])
        left: dict[int, int] = {}
        clock = 0.0
        while waiting or left:
            if not left:
                clock = max(clock, arrival[waiting[0]])
            while waiting and arrival[waiting[0]] <= clock:
                i = waiting.pop(0)
                clock += prefill[i]
                if not prefill_workers:
                    first[i] = clock
                last[i] = first[i]
                if trace.output[i] > 1:
                    left[i] = int(trace.output[i]) - 1
            if left:
                clock += decode_time + sequence_time * len(left)
                for i in list(left):
                    left[i] -= 1
                    if left[i] == 0:
                        last[i] = clock
                        del left[i]
    return PhaseResult(
        ttft=first - trace.arrival,
        tpot=(last - first) / np.maximum(trace.output - 1, 1),
    )
