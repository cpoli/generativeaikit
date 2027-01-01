"""Grammar-constrained decoding: compile a regular expression to an FSM and index it by token.

Willard and Louf (2023) made structured generation cheap by compiling the grammar to a
deterministic finite-state machine *once* and precomputing, for every state, which
vocabulary tokens keep the text inside the language. Decoding then masks the logits
with one table lookup per step, and every completed output parses.

:func:`compile_regex` builds the DFA from scratch: a recursive-descent parser, Thompson's
(1968) construction of an NFA, the subset construction (Rabin and Scott, 1959) and
pruning of states that cannot reach an accepting one.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from generativeaikit import _validation
from generativeaikit.decoding.core.base import FSM, BoolArray, FloatArray, IntArray, TokenIndex
from generativeaikit.decoding.systems.generation import Processor

__all__ = [
    "arithmetic_regex",
    "compile_regex",
    "grammar_processor",
    "token_index",
]

_Node = tuple[Any, ...]  # ("set", chars) | ("cat", parts) | ("alt", parts) | ("star", node)


@dataclass
class _Parser:
    pattern: str
    alphabet: str
    i: int = 0

    def error(self, msg: str) -> ValueError:
        return ValueError(f"bad regex at position {self.i}: {msg}")

    def peek(self) -> str | None:
        return self.pattern[self.i] if self.i < len(self.pattern) else None

    def take(self) -> str:
        ch = self.peek()
        if ch is None:
            raise self.error("unexpected end")
        self.i += 1
        return ch

    def chars(self, chars: str) -> _Node:
        bad = [c for c in chars if c not in self.alphabet]
        if bad:
            raise self.error(f"{bad[0]!r} is not in the alphabet")
        return ("set", frozenset(chars))

    def parse(self) -> _Node:
        node = self.alt()
        if self.peek() is not None:
            raise self.error("unbalanced ')'")
        return node

    def alt(self) -> _Node:
        options = [self.concat()]
        while self.peek() == "|":
            self.i += 1
            options.append(self.concat())
        return options[0] if len(options) == 1 else ("alt", options)

    def concat(self) -> _Node:
        parts: list[_Node] = []
        while self.peek() not in (None, "|", ")"):
            parts.append(self.repeat())
        return ("cat", parts)

    def repeat(self) -> _Node:
        node = self.atom()
        while self.peek() in ("*", "+", "?", "{"):
            op = self.take()
            if op == "*":
                node = ("star", node)
            elif op == "+":
                node = ("cat", [node, ("star", node)])
            elif op == "?":
                node = ("alt", [node, ("cat", [])])
            else:
                lo, hi = self.bounds()
                opt = ("alt", [node, ("cat", [])])
                tail = [("star", node)] if hi is None else [opt] * (hi - lo)
                node = ("cat", [node] * lo + tail)
        return node

    def bounds(self) -> tuple[int, int | None]:
        end = self.pattern.find("}", self.i)
        if end < 0:
            raise self.error("unclosed '{'")
        body, self.i = self.pattern[self.i : end], end + 1
        lo_s, comma, hi_s = body.partition(",")
        try:
            lo = int(lo_s)
            hi = (None if hi_s == "" else int(hi_s)) if comma else lo
        except ValueError:
            raise self.error(f"bad repetition {{{body}}}") from None
        if lo < 0 or (hi is not None and hi < lo):
            raise self.error(f"bad repetition {{{body}}}")
        return lo, hi

    def atom(self) -> _Node:
        ch = self.take()
        if ch == "(":
            node = self.alt()
            if self.peek() != ")":
                raise self.error("unclosed '('")
            self.i += 1
            return node
        if ch == "[":
            return self.charclass()
        if ch == "\\":
            return self.escape()
        if ch == ".":
            return ("set", frozenset(self.alphabet))
        if ch in "*+?{":
            raise self.error(f"nothing to repeat before {ch!r}")
        return self.chars(ch)

    def escape(self) -> _Node:
        ch = self.take()
        return self.chars("0123456789") if ch == "d" else self.chars(ch)

    def charclass(self) -> _Node:
        negate = self.peek() == "^"
        self.i += negate
        members: set[str] = set()
        first = True
        while first or self.peek() != "]":
            first = False
            ch = self.take()
            if ch == "\\":
                ch = self.take()
            if self.peek() == "-" and self.pattern[self.i + 1 : self.i + 2] not in ("", "]"):
                self.i += 1
                hi = self.take()
                if hi < ch:
                    raise self.error(f"bad range {ch}-{hi}")
                members.update(chr(c) for c in range(ord(ch), ord(hi) + 1))
            else:
                members.add(ch)
        self.i += 1
        if negate:
            return ("set", frozenset(c for c in self.alphabet if c not in members))
        return self.chars("".join(sorted(members)))


class _NFA:
    def __init__(self) -> None:
        self.eps: list[list[int]] = []
        self.edges: list[list[tuple[frozenset[str], int]]] = []

    def state(self) -> int:
        self.eps.append([])
        self.edges.append([])
        return len(self.eps) - 1

    def build(self, node: _Node) -> tuple[int, int]:
        s, e = self.state(), self.state()
        kind = node[0]
        if kind == "set":
            self.edges[s].append((node[1], e))
        elif kind == "cat":
            cur = s
            for part in node[1]:
                a, b = self.build(part)
                self.eps[cur].append(a)
                cur = b
            self.eps[cur].append(e)
        elif kind == "alt":
            for part in node[1]:
                a, b = self.build(part)
                self.eps[s].append(a)
                self.eps[b].append(e)
        else:  # star
            a, b = self.build(node[1])
            self.eps[s] += [a, e]
            self.eps[b] += [a, e]
        return s, e

    def closure(self, states: set[int]) -> frozenset[int]:
        stack, seen = list(states), set(states)
        while stack:
            for t in self.eps[stack.pop()]:
                if t not in seen:
                    seen.add(t)
                    stack.append(t)
        return frozenset(seen)


def compile_regex(pattern: str, alphabet: str) -> FSM:
    """Compile a regular expression over ``alphabet`` to a minimal-live DFA.

    Supported syntax: literals, ``\\`` escapes, ``\\d``, ``.`` (any character of the
    alphabet), classes ``[a-z0-9]`` and ``[^...]``, groups, ``|``, ``*``, ``+``, ``?``
    and ``{m}``, ``{m,n}``, ``{m,}``. The match is always the whole string.

    Parameters
    ----------
    pattern : str
        The regular expression.
    alphabet : str
        Every character that may occur, each once. Their order sets the columns of the result.

    Returns
    -------
    FSM
        The machine, with start state ``0`` and only states that can still reach acceptance.

    Raises
    ------
    ValueError
        Bad syntax, a character outside ``alphabet``, or an empty language.

    Examples
    --------
    >>> fsm = compile_regex("a(b|c)*d", "abcd")
    >>> fsm.accepts("abcbd"), fsm.accepts("abca")
    (True, False)
    """
    if len(set(alphabet)) != len(alphabet) or not alphabet:
        raise ValueError("alphabet must be non-empty with distinct characters")
    nfa = _NFA()
    start, final = nfa.build(_Parser(pattern, alphabet).parse())
    ids: dict[frozenset[int], int] = {nfa.closure({start}): 0}
    order = list(ids)
    rows: list[list[int]] = []
    for subset in order:
        row = []
        for ch in alphabet:
            nxt = {t for s in subset for chars, t in nfa.edges[s] if ch in chars}
            if not nxt:
                row.append(-1)
                continue
            target = nfa.closure(nxt)
            if target not in ids:
                ids[target] = len(order)
                order.append(target)
            row.append(ids[target])
        rows.append(row)
    trans = np.array(rows, dtype=np.int64)
    accepting = np.array([final in s for s in order])
    live = _co_reachable(trans, accepting)
    if not live[0]:
        raise ValueError("the regex matches nothing")
    renumber = np.where(live, np.cumsum(live) - 1, -1)
    trans = np.where(trans >= 0, renumber[trans], -1)[live]
    return FSM(trans, accepting[live], alphabet)


def _co_reachable(next_state: IntArray, accepting: BoolArray) -> BoolArray:
    """States from which an accepting state is reachable along ``next_state`` edges."""
    live: BoolArray = accepting.copy()
    while True:
        safe = np.where(next_state >= 0, next_state, 0)
        grow = live | np.any((next_state >= 0) & live[safe], axis=1)
        if np.array_equal(grow, live):
            return live
        live = grow


def token_index(fsm: FSM, tokens: Sequence[str]) -> TokenIndex:
    """Precompute the state each token string leads to from each FSM state.

    A token is allowed in a state if reading its characters stays inside the FSM and
    ends in a state from which some *token* sequence reaches acceptance; this is
    Willard and Louf's index, built once in :math:`O(|S| \\cdot |V|)` walks.

    Parameters
    ----------
    fsm : FSM
        The machine, with ``S`` states.
    tokens : sequence of str
        The ``V`` token strings in id order, none of them empty.

    Returns
    -------
    TokenIndex
        The table ``(S, V)`` of next states.

    Examples
    --------
    >>> fsm = compile_regex("ab+", "ab")
    >>> idx = token_index(fsm, ["a", "b", "bb", "ba"])
    >>> idx.allowed(0).tolist(), bool(idx.accepting[idx.walk(np.array([0, 2, 1]))])
    ([True, False, False, False], True)
    """
    if any(t == "" for t in tokens):
        raise ValueError("tokens must be non-empty strings")
    nxt = np.array(
        [[fsm.walk(t, s) for t in tokens] for s in range(fsm.n_states)], dtype=np.int64
    ).reshape(fsm.n_states, len(tokens))
    live = _co_reachable(nxt, fsm.accepting)
    safe = np.where(nxt >= 0, nxt, 0)
    nxt = np.where((nxt >= 0) & live[safe] & live[:, None], nxt, -1)
    return TokenIndex(nxt, fsm.accepting.copy())


def grammar_processor(index: TokenIndex, eos: int | None = None) -> Processor:
    """A processor masking every token that would leave the language.

    It walks the prompt and the generated tokens through ``index`` (so the prompt must
    itself be a prefix of the language) and allows ``eos`` exactly in accepting states.

    Parameters
    ----------
    index : TokenIndex
        The table from :func:`token_index`, with one column per token id of the model.
    eos : int, optional
        The end token. Without it, generation has no way to stop early and fails in a state that
        allows no token.

    Returns
    -------
    callable
        ``(prompt, generated, logits) -> logits``, for the ``processors`` of
        :func:`~generativeaikit.decoding.generate`.
    """

    def process(prompt: IntArray, generated: IntArray, logits: FloatArray) -> FloatArray:
        state = index.walk(np.concatenate([prompt, generated]))
        if state < 0:
            raise ValueError("the prompt and generated tokens left the grammar")
        mask = index.allowed(state).copy()
        if eos is not None:
            mask[eos] = bool(index.accepting[state])
        out: FloatArray = np.where(mask, logits, -np.inf)
        return out

    return process


def arithmetic_regex(digits: int) -> str:
    """Regular expression for :func:`generativeaikit.datasets.arithmetic` problems with answers.

    The language is ``a+b=c`` or ``a*b=c`` with up to ``digits`` digits per operand and ``2 *
    digits`` in the result, without the final ``.``. Only the form is constrained: the answer may be
    wrong.

    Parameters
    ----------
    digits : int
        Most digits per operand, at least 1.

    Returns
    -------
    str
        The pattern, for :func:`compile_regex`.

    Examples
    --------
    >>> arithmetic_regex(2)
    '[0-9]{1,2}[+*][0-9]{1,2}=[0-9]{1,4}'
    """
    _validation.integer(digits, "digits", minimum=1)
    return f"[0-9]{{1,{digits}}}[+*][0-9]{{1,{digits}}}=[0-9]{{1,{2 * digits}}}"
