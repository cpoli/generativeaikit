"""KV-cache management for serving: PagedAttention's block tables and H2O eviction.

Everything runs on simulated request traces and slot counts; no request ever reaches a
model or a network.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.efficiency.core.base import EvictionResult, Requests, ServingResult

__all__ = [
    "BlockAllocator",
    "evict_attention",
    "paged_attention",
    "request_trace",
    "simulate_serving",
]

Array = npt.NDArray[Any]


def request_trace(
    n: int,
    seed: int = 0,
    rate: float = 0.5,
    prompt: tuple[int, int] = (8, 64),
    output: tuple[int, int] = (8, 128),
) -> Requests:
    """Poisson arrivals with uniformly distributed prompt and output lengths.

    Parameters
    ----------
    n : int
        Number of requests.
    seed : int
        Seed of the trace.
    rate : float
        Mean arrivals per decoding step.
    prompt, output : tuple of int
        Inclusive ``(low, high)`` token counts.

    Returns
    -------
    Requests

    Examples
    --------
    >>> from generativeaikit import efficiency as ef
    >>> t = ef.request_trace(5, seed=0)
    >>> t.n, bool(t.prompt.min() >= 8), bool((t.arrival[1:] >= t.arrival[:-1]).all())
    (5, True, True)
    """
    _validation.integer(n, "n", minimum=1)
    _validation.seed(seed)
    _validation.positive(rate, "rate")
    for lo, hi in (prompt, output):
        if not 1 <= lo <= hi:
            raise ValueError(f"length range ({lo}, {hi}) needs 1 <= low <= high")
    rng = np.random.default_rng(seed)
    arrival = np.floor(np.cumsum(rng.exponential(1.0 / rate, size=n))).astype(np.int64)
    return Requests(
        arrival=arrival - arrival[0],
        prompt=rng.integers(prompt[0], prompt[1] + 1, size=n),
        output=rng.integers(output[0], output[1] + 1, size=n),
    )


class BlockAllocator:
    """A pool of fixed-size KV blocks with per-sequence block tables.

    A sequence's logical tokens ``0, 1, 2, ...`` live in physical blocks listed by its
    block table; blocks need not be contiguous, so the only waste is the unfilled tail of
    each sequence's last block. :meth:`fork` lets a child share every block of its
    parent (reference counted); the first append to a shared, partly filled block copies
    it (copy-on-write), as in parallel sampling and beam search.

    Parameters
    ----------
    num_blocks : int
        Physical blocks in the pool.
    block_size : int
        Token slots per block, 16 in vLLM.

    References
    ----------
    Kwon, Li, Zhuang, Sheng, Zheng, Yu, Gonzalez, Zhang and Stoica, *Efficient Memory
    Management for Large Language Model Serving with PagedAttention*, SOSP 2023,
    Sections 4.1 to 4.4.

    Examples
    --------
    >>> from generativeaikit import efficiency as ef
    >>> pool = ef.BlockAllocator(4, block_size=2)
    >>> [pool.append(0) for _ in range(3)]
    [(0, 0, None), (0, 1, None), (1, 0, None)]
    >>> pool.fork(0, 1)
    >>> pool.append(1), pool.tables[1], pool.num_free
    ((2, 1, 1), [0, 2], 1)
    """

    def __init__(self, num_blocks: int, block_size: int = 16) -> None:
        _validation.integer(num_blocks, "num_blocks", minimum=1)
        _validation.integer(block_size, "block_size", minimum=1)
        self.block_size = block_size
        self.ref = np.zeros(num_blocks, dtype=np.int64)
        self._free = list(range(num_blocks - 1, -1, -1))
        self.tables: dict[int, list[int]] = {}
        self.lengths: dict[int, int] = {}

    @property
    def num_free(self) -> int:
        """The number of physical blocks that no sequence references."""
        return len(self._free)

    def can_append(self, seq: int) -> bool:
        """Whether :meth:`append` would succeed.

        It fails only when the next token needs a new block, for a full last block or a
        copy-on-write, and the pool has none free.

        Parameters
        ----------
        seq : int
            Sequence id; an unknown id counts as an empty sequence.

        Returns
        -------
        bool
        """
        length = self.lengths.get(seq, 0)
        table = self.tables.get(seq, [])
        if length % self.block_size == 0:
            return self.num_free > 0
        return self.ref[table[-1]] == 1 or self.num_free > 0

    def _take(self) -> int:
        if not self._free:
            raise MemoryError("no free KV blocks")
        block = self._free.pop()
        self.ref[block] = 1
        return block

    def append(self, seq: int) -> tuple[int, int, int | None]:
        """Reserve the slot for the next token of ``seq``.

        Parameters
        ----------
        seq : int
            Sequence id; a new id starts an empty sequence.

        Returns
        -------
        tuple
            ``(block, offset, copied_from)``: where the token's key and value go, and the
            block whose contents must first be copied into ``block`` (copy-on-write), or
            None.

        Raises
        ------
        MemoryError
            The pool is out of blocks.
        """
        table = self.tables.setdefault(seq, [])
        length = self.lengths.get(seq, 0)
        offset = length % self.block_size
        copied: int | None = None
        if offset == 0:
            table.append(self._take())
        elif self.ref[table[-1]] > 1:
            copied = table[-1]
            table[-1] = self._take()
            self.ref[copied] -= 1
        self.lengths[seq] = length + 1
        return table[-1], offset, copied

    def fork(self, parent: int, child: int) -> None:
        """Make ``child`` a copy of ``parent`` that shares all of its blocks.

        Parameters
        ----------
        parent : int
            Id of an existing sequence.
        child : int
            Id of the new sequence.

        Raises
        ------
        ValueError
            ``child`` already exists.
        """
        if child in self.tables:
            raise ValueError(f"sequence {child} already exists")
        table = self.tables[parent]
        self.ref[table] += 1
        self.tables[child] = list(table)
        self.lengths[child] = self.lengths[parent]

    def free(self, seq: int) -> None:
        """Forget ``seq`` and release its blocks; blocks still shared stay allocated.

        Parameters
        ----------
        seq : int
            Id of an existing sequence.
        """
        for block in self.tables.pop(seq):
            self.ref[block] -= 1
            if self.ref[block] == 0:
                self._free.append(block)
        del self.lengths[seq]


def paged_attention(q: Array, k_pool: Array, v_pool: Array, table: list[int], length: int) -> Array:
    """One query attending to a sequence whose keys and values are scattered in blocks.

    Parameters
    ----------
    q : numpy.ndarray
        ``(d,)`` query.
    k_pool, v_pool : numpy.ndarray
        ``(num_blocks, block_size, d)`` physical KV blocks.
    table : list of int
        The sequence's block table.
    length : int
        Tokens in the sequence.

    Returns
    -------
    numpy.ndarray
        ``(d,)`` output, equal to attention over the gathered contiguous keys.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import efficiency as ef
    >>> pool = np.arange(12.0).reshape(3, 2, 2)
    >>> ef.paged_attention(np.zeros(2), pool, pool, [2, 0], 3).tolist()
    [6.0, 7.0]
    """
    _validation.integer(length, "length", minimum=1)
    block_size = k_pool.shape[1]
    if len(table) * block_size < length:
        raise ValueError(f"{len(table)} blocks of {block_size} cannot hold {length} tokens")
    k = k_pool[table].reshape(-1, k_pool.shape[2])[:length]
    v = v_pool[table].reshape(-1, v_pool.shape[2])[:length]
    s = k @ q / math.sqrt(q.shape[0])
    p = np.exp(s - np.max(s))
    return np.asarray(p @ v / p.sum(), dtype=np.float64)


def simulate_serving(
    trace: Requests,
    capacity: int,
    policy: Literal["contiguous", "paged"] = "paged",
    block_size: int = 16,
    max_len: int | None = None,
    batching: Literal["continuous", "static"] = "continuous",
) -> ServingResult:
    """Serve a trace by batched decoding under a KV pool of ``capacity`` token slots.

    At every step the waiting requests are admitted first come, first served while
    memory allows, and then each running request decodes one token. ``"contiguous"``
    reserves ``max_len`` slots per request up front, as systems before vLLM did, since the
    output length is unknown; ``"paged"`` allocates ``block_size``-token blocks on demand
    through :class:`BlockAllocator`, and when the pool runs dry it preempts the latest
    admitted request, which later restarts from its prompt (recomputation).

    ``"continuous"`` batching reschedules after every step, so a finished request returns at
    once and a waiting one takes its place. ``"static"`` batching, the earlier practice,
    admits requests only when the batch is empty and returns them all when the longest is
    done; until then the finished ones hold their slots.

    Parameters
    ----------
    trace : Requests
        The requests.
    capacity : int
        KV slots in the pool.
    policy : {"contiguous", "paged"}
        Allocation scheme.
    block_size : int
        Slots per block for ``"paged"``.
    max_len : int, optional
        Slots reserved per request for ``"contiguous"``; by default the longest
        ``prompt + output`` in the trace.
    batching : {"continuous", "static"}
        When requests join and leave the batch. ``"static"`` needs the ``"contiguous"``
        policy.

    Returns
    -------
    ServingResult

    Raises
    ------
    ValueError
        A single request cannot fit in the pool, or ``"static"`` is asked of the paged
        policy.

    References
    ----------
    Yu, Jeong, Kim, Kim and Chun, *Orca: A Distributed Serving System for Transformer-Based
    Generative Models*, OSDI 2022 (iteration-level scheduling).

    Examples
    --------
    >>> from generativeaikit import efficiency as ef
    >>> t = ef.request_trace(40, seed=0, rate=1.0)
    >>> paged = ef.simulate_serving(t, 2048, "paged")
    >>> flat = ef.simulate_serving(t, 2048, "contiguous")
    >>> bool(paged.waste < flat.waste), bool(paged.throughput > flat.throughput)
    (True, True)
    """
    _validation.integer(capacity, "capacity", minimum=1)
    _validation.integer(block_size, "block_size", minimum=1)
    if policy not in ("contiguous", "paged"):
        raise ValueError(f"policy must be 'contiguous' or 'paged', not {policy!r}")
    if batching not in ("continuous", "static"):
        raise ValueError(f"batching must be 'continuous' or 'static', not {batching!r}")
    if batching == "static" and policy != "contiguous":
        raise ValueError("static batching needs policy='contiguous'")
    need = trace.prompt + trace.output
    longest = int(need.max())
    reserve = longest if max_len is None else max_len
    if reserve < longest:
        raise ValueError(f"max_len={reserve} is shorter than the longest request ({longest})")
    if policy == "contiguous" and reserve > capacity:
        raise ValueError(f"one request needs {reserve} slots but the pool has {capacity}")
    pool = BlockAllocator(capacity // block_size, block_size)
    if policy == "paged" and math.ceil(longest / block_size) > pool.ref.size:
        raise ValueError(f"one request needs {longest} slots but the pool has {capacity}")
    order = np.argsort(trace.arrival, kind="stable")
    waiting: list[int] = []
    arrived = 0
    running: list[int] = []
    generated = np.zeros(trace.n, dtype=np.int64)
    finished = np.full(trace.n, -1, dtype=np.int64)
    rows: list[tuple[int, int, int]] = []
    preemptions = 0
    step = 0
    while (finished < 0).any():
        while arrived < trace.n and trace.arrival[order[arrived]] <= step:
            waiting.append(int(order[arrived]))
            arrived += 1
        joining = batching == "continuous" or not running
        while waiting and joining:
            r = waiting[0]
            if policy == "contiguous":
                if (len(running) + 1) * reserve > capacity:
                    break
            else:
                if math.ceil((trace.prompt[r] + 1) / block_size) > pool.num_free:
                    break
                for _ in range(int(trace.prompt[r])):
                    pool.append(r)
            running.append(waiting.pop(0))
        decoded = 0
        for r in list(running):
            if r not in running:  # preempted earlier in this step
                continue
            if generated[r] == trace.output[r]:  # done, but held by a static batch
                continue
            if policy == "paged":
                while not pool.can_append(r):
                    victim = running.pop()
                    pool.free(victim)
                    generated[victim] = 0
                    waiting.insert(0, victim)
                    preemptions += 1
                    if victim == r:
                        break
                if r not in running:
                    continue
                pool.append(r)
            generated[r] += 1
            decoded += 1
        if policy == "paged":
            used = sum(pool.lengths.values())
            reserved = (pool.ref.size - pool.num_free) * block_size
        else:
            used = int(sum(trace.prompt[r] + generated[r] for r in running))
            reserved = len(running) * reserve
        rows.append((decoded, used, reserved))
        done = [r for r in running if generated[r] == trace.output[r]]
        if batching == "continuous" or len(done) == len(running):
            for r in done:
                running.remove(r)
                finished[r] = step
                if policy == "paged":
                    pool.free(r)
        step += 1
    data = np.array(rows, dtype=np.int64)
    return ServingResult(
        running=data[:, 0],
        used=data[:, 1],
        reserved=data[:, 2],
        finished=finished,
        preemptions=preemptions,
        capacity=capacity,
    )


def evict_attention(
    q: Array,
    k: Array,
    v: Array,
    budget: int,
    policy: Literal["h2o", "recent", "random"] = "h2o",
    recent: int | None = None,
    seed: int = 0,
) -> EvictionResult:
    """Causal decoding with at most ``budget`` keys kept in the KV cache.

    At step ``t`` key ``t`` joins the cache; if it then holds more than ``budget`` keys,
    one is evicted, and query ``t`` attends to what is left. ``"recent"`` keeps a sliding
    window; ``"h2o"`` always keeps the ``recent`` newest keys and evicts, among the
    others, the one with the least *accumulated* attention so far (the heavy hitters
    survive); ``"random"`` evicts a random key outside the recent window.

    Parameters
    ----------
    q, k, v : numpy.ndarray
        ``(T, d)`` queries, keys and values of one head.
    budget : int
        Cache size, at least 1.
    policy : {"h2o", "recent", "random"}
        Eviction rule.
    recent : int, optional
        Recent-window size for ``"h2o"`` and ``"random"``, by default ``budget // 2``.
    seed : int
        Seed for ``"random"``.

    Returns
    -------
    EvictionResult

    References
    ----------
    Zhang, Sheng, Zhou, Chen, Zheng, Cai, Song, Tian, Ré, Barrett, Wang and Chen,
    *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language
    Models*, NeurIPS 2023, Algorithm 1.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import efficiency as ef
    >>> rng = np.random.default_rng(0)
    >>> q, k, v = rng.normal(size=(3, 30, 4))
    >>> k[0] = 3 * q.mean(axis=0) / np.linalg.norm(q.mean(axis=0)) ** 2 * 4  # a sink
    >>> h2o = ef.evict_attention(q, k, v, 8, "h2o")
    >>> bool(h2o.kept[:, 0].all()), bool(h2o.error < ef.evict_attention(q, k, v, 8, "recent").error)
    (True, True)
    """
    q = _validation.array(q, "q", ndim=2)
    k = _validation.array(k, "k", shape=q.shape)
    v = _validation.array(v, "v", ndim=2)
    _validation.integer(budget, "budget", minimum=1)
    _validation.seed(seed)
    if policy not in ("h2o", "recent", "random"):
        raise ValueError(f"policy must be 'h2o', 'recent' or 'random', not {policy!r}")
    window = budget // 2 if recent is None else recent
    if not 0 <= window <= budget:
        raise ValueError(f"recent must be in [0, budget], not {window}")
    T, d = q.shape
    rng = np.random.default_rng(seed)
    scores = q @ k.T / math.sqrt(d)
    kept = np.zeros((T, T), dtype=bool)
    cache: list[int] = []
    acc = np.zeros(T)
    out = np.empty((T, v.shape[1]))
    full = np.empty_like(out)
    for t in range(T):
        cache.append(t)
        if len(cache) > budget:
            if policy == "recent" or window == budget:
                cache.pop(0)
            else:
                old = cache[: len(cache) - window]
                if policy == "h2o":
                    victim = old[int(np.argmin(acc[old]))]
                else:
                    victim = old[int(rng.integers(len(old)))]
                cache.remove(victim)
        kept[t, cache] = True
        s = scores[t, cache]
        p = np.exp(s - np.max(s))
        p /= p.sum()
        acc[cache] += p
        out[t] = p @ v[cache]
        f = np.exp(scores[t, : t + 1] - scores[t, : t + 1].max())
        full[t] = f @ v[: t + 1] / f.sum()
    return EvictionResult(out=out, full=full, kept=kept)
