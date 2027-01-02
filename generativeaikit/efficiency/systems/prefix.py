"""Prefix caching: a radix tree of token sequences whose keys and values are still in memory."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation

__all__ = ["PrefixCache", "prefix_hit_rate"]

Array = npt.NDArray[Any]


class _Node:
    def __init__(self, tokens: tuple[int, ...], parent: _Node | None, used: int) -> None:
        self.tokens = tokens
        self.parent = parent
        self.used = used
        self.children: dict[int, _Node] = {}


def _common(a: Sequence[int], b: Sequence[int]) -> int:
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return n


class PrefixCache:
    """The bookkeeping of RadixAttention: which token prefixes have cached keys and values.

    Sequences are stored in a radix tree, one node per run of tokens with no branch, so a
    prefix shared by many requests is stored once. When the pool is full, the least recently
    used leaf goes first; a shared prefix outlives the branches that hang from it.

    Parameters
    ----------
    capacity : int
        Most tokens held.

    References
    ----------
    Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs*,
    NeurIPS 2024, Section 3.

    Examples
    --------
    >>> from generativeaikit import efficiency as ef
    >>> cache = ef.PrefixCache(capacity=100)
    >>> cache.insert([1, 2, 3, 4])
    0
    >>> cache.match([1, 2, 9]), cache.insert([1, 2, 9]), cache.size
    (2, 0, 5)
    """

    def __init__(self, capacity: int) -> None:
        _validation.integer(capacity, "capacity", minimum=1)
        self.capacity = capacity
        self.size = 0
        self._clock = 0
        self._root = _Node((), None, 0)

    def match(self, tokens: Sequence[int]) -> int:
        """The length of the longest cached prefix of ``tokens``.

        Parameters
        ----------
        tokens : sequence of int
            A request's token ids.

        Returns
        -------
        int
            Number of leading tokens whose keys and values need not be computed.
        """
        node, done = self._root, 0
        while done < len(tokens) and (child := node.children.get(tokens[done])) is not None:
            n = _common(child.tokens, tokens[done:])
            done += n
            if n < len(child.tokens):
                break
            node = child
        return done

    def insert(self, tokens: Sequence[int]) -> int:
        """Store ``tokens``, marking their path as just used and evicting leaves if needed.

        If the whole sequence does not fit, its longest prefix that does is stored.

        Parameters
        ----------
        tokens : sequence of int
            A request's token ids.

        Returns
        -------
        int
            Number of tokens evicted to make room.
        """
        self._clock += 1
        seq = tuple(tokens)
        node, done = self._root, 0
        path = {id(node)}
        while done < len(seq) and (child := node.children.get(seq[done])) is not None:
            n = _common(child.tokens, seq[done:])
            if n < len(child.tokens):
                child = self._split(child, n)
            child.used = self._clock
            path.add(id(child))
            node, done = child, done + n
        evicted = 0
        new = seq[done:]
        while self.size + len(new) > self.capacity:
            leaves = [x for x in self._leaves() if id(x) not in path]
            if not leaves:
                break
            leaf = min(leaves, key=lambda x: x.used)
            assert leaf.parent is not None
            del leaf.parent.children[leaf.tokens[0]]
            self.size -= len(leaf.tokens)
            evicted += len(leaf.tokens)
        new = new[: self.capacity - self.size]
        if new:
            node.children[new[0]] = _Node(new, node, self._clock)
            self.size += len(new)
        return evicted

    def _split(self, node: _Node, n: int) -> _Node:
        """Cut ``node`` after ``n`` tokens and return the new upper part."""
        assert node.parent is not None
        top = _Node(node.tokens[:n], node.parent, node.used)
        node.parent.children[top.tokens[0]] = top
        node.tokens, node.parent = node.tokens[n:], top
        top.children[node.tokens[0]] = node
        return top

    def _leaves(self) -> list[_Node]:
        out, stack = [], [self._root]
        while stack:
            node = stack.pop()
            if node.children:
                stack.extend(node.children.values())
            elif node.parent is not None:
                out.append(node)
        return out


def prefix_hit_rate(
    requests: Sequence[Sequence[int]], capacity: int, order: str = "arrival"
) -> float:
    """Share of the prompt tokens found in a :class:`PrefixCache`, serving one request at a time.

    Parameters
    ----------
    requests : sequence of sequence of int
        Token ids of the waiting requests, in order of arrival.
    capacity : int
        Tokens the cache holds.
    order : {"arrival", "longest-prefix"}
        Serve first come, first served, or always the waiting request with the longest cached
        prefix (ties by arrival).

    Returns
    -------
    float
        Cached tokens over all tokens, in ``[0, 1]``.

    References
    ----------
    Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs*,
    NeurIPS 2024, Section 3.

    Examples
    --------
    >>> from generativeaikit import efficiency as ef
    >>> chats = [[1, 1, 1, 5], [2, 2, 2, 6], [1, 1, 1, 7], [2, 2, 2, 8]]
    >>> ef.prefix_hit_rate(chats, capacity=4)
    0.0
    >>> ef.prefix_hit_rate(chats, capacity=4, order="longest-prefix")
    0.375
    """
    if order not in ("arrival", "longest-prefix"):
        raise ValueError('order must be "arrival" or "longest-prefix"')
    waiting = [tuple(r) for r in requests]
    total = sum(map(len, waiting))
    if total == 0:
        raise ValueError("requests need at least one token")
    cache = PrefixCache(capacity)
    hits = 0
    while waiting:
        best = 0
        if order == "longest-prefix":
            best = int(np.argmax([cache.match(r) for r in waiting]))
        request = waiting.pop(best)
        hits += cache.match(request)
        cache.insert(request)
    return hits / total
