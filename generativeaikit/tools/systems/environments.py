"""Simulated tools for agents: a calculator, a key-value store, a toy table and a gridworld.

Every tool is a plain Python object that takes a string argument and returns a string
observation, so a policy can call it through :class:`ToolBox` with actions written
``Tool[argument]``. Nothing an agent writes is ever executed: the calculator parses
arithmetic with its own recursive-descent grammar, and the table answers one fixed query
form parsed by a regular expression (scope rule D3).

References
----------
S. Yao, J. Zhao, D. Yu, N. Du, I. Shafran, K. Narasimhan and Y. Cao, "ReAct: synergizing
reasoning and acting in language models", *ICLR*, 2023 (arXiv:2210.03629, 2022): the
``Tool[argument]`` action format.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from generativeaikit import _validation
from generativeaikit.tools.utils import as_rng

__all__ = [
    "Calculator",
    "Company",
    "GridWorld",
    "KeyValueStore",
    "SQLTable",
    "ToolBox",
    "parse_action",
    "random_company",
]

_ACTION = re.compile(r"^\s*([A-Za-z_]+)\[(.*)\]\s*$", re.S)


def parse_action(action: str) -> tuple[str, str] | None:
    """Split ``Tool[argument]`` into its name and argument, or ``None`` if malformed.

    Parameters
    ----------
    action : str
        What the agent wrote.

    Returns
    -------
    tuple of str or None
        The tool name and its argument.

    Examples
    --------
    >>> parse_action("Calculator[2 * (3 + 4)]")
    ('Calculator', '2 * (3 + 4)')
    >>> parse_action("just text") is None
    True
    """
    m = _ACTION.match(action)
    return None if m is None else (m.group(1), m.group(2))


class Calculator:
    """Exact rational arithmetic on ``+ - * /``, parentheses and unary minus.

    A recursive-descent parser over the grammar ``expr := term (('+'|'-') term)*``,
    ``term := factor (('*'|'/') factor)*``, ``factor := '-' factor | number | '(' expr
    ')'``. Integers stay integers; division yields a decimal rounded to 6 places. Errors
    are returned as observations, never raised, as an agent's tool would see them.

    >>> calc = Calculator()
    >>> calc("2 * (3 + 4) - -1"), calc("7 / 2"), calc("1 / 0"), calc("2 +")
    ('15', '3.5', 'error: division by zero', 'error: unexpected end')
    """

    _TOKEN = re.compile(r"\s*(\d+(?:\.\d+)?|[-+*/()])")

    def __call__(self, expression: str) -> str:
        try:
            value = self.evaluate(expression)
        except (ValueError, ZeroDivisionError) as err:
            return f"error: {err}"
        return self.format(value)

    @staticmethod
    def format(value: float) -> str:
        """``value`` as an integer when it is one, else rounded to 6 decimals.

        Parameters
        ----------
        value : float
            The number to print.

        Returns
        -------
        str
            The text an agent reads.
        """
        r = round(value, 6)
        return str(int(r)) if r == int(r) else str(r)

    def evaluate(self, expression: str) -> float:
        """The value of ``expression``; raises ``ValueError`` on a syntax error.

        Calling the calculator instead returns the error as text.

        Parameters
        ----------
        expression : str
            An arithmetic expression.

        Returns
        -------
        float
            The value, before any rounding.
        """
        tokens: list[str] = []
        pos = 0
        expression = expression.rstrip()
        while pos < len(expression):
            m = self._TOKEN.match(expression, pos)
            if m is None:
                raise ValueError(f"bad character {expression[pos:].strip()[0]!r}")
            tokens.append(m.group(1))
            pos = m.end()
        self._tokens, self._i = tokens, 0
        value = self._expr()
        if self._i != len(tokens):
            raise ValueError(f"unexpected {tokens[self._i]!r}")
        return value

    def _peek(self) -> str | None:
        return self._tokens[self._i] if self._i < len(self._tokens) else None

    def _take(self) -> str:
        tok = self._peek()
        if tok is None:
            raise ValueError("unexpected end")
        self._i += 1
        return tok

    def _expr(self) -> float:
        value = self._term()
        while self._peek() in ("+", "-"):
            value = value + self._term() if self._take() == "+" else value - self._term()
        return value

    def _term(self) -> float:
        value = self._factor()
        while self._peek() in ("*", "/"):
            if self._take() == "*":
                value *= self._factor()
            else:
                d = self._factor()
                if d == 0:
                    raise ZeroDivisionError("division by zero")
                value /= d
        return value

    def _factor(self) -> float:
        tok = self._take()
        if tok == "-":
            return -self._factor()
        if tok == "(":
            value = self._expr()
            if self._take() != ")":
                raise ValueError("expected ')'")
            return value
        if tok in "+*/)":
            raise ValueError(f"unexpected {tok!r}")
        return float(tok)


class KeyValueStore:
    """A dictionary tool: ``key`` looks up, ``key=value`` stores. Keys are case-sensitive.

    Parameters
    ----------
    data : mapping of str to str, optional
        Initial contents. Default: empty.

    Examples
    --------
    >>> kv = KeyValueStore({"Alice": "Bob"})
    >>> kv("Alice"), kv("alice"), kv("x = 3"), kv("x")
    ('Bob', 'not found: alice', 'stored x', '3')
    """

    def __init__(self, data: Mapping[str, str] | None = None) -> None:
        self.data = dict(data or {})

    def __call__(self, argument: str) -> str:
        if "=" in argument:
            key, value = (s.strip() for s in argument.split("=", 1))
            self.data[key] = value
            return f"stored {key}"
        key = argument.strip()
        return self.data.get(key, f"not found: {key}")


class SQLTable:
    """A one-table database answering ``SELECT col WHERE col = value``.

    The only query form; anything else returns a syntax error.

    Parameters
    ----------
    columns : tuple of str
        Column names.
    rows : list of tuple of str
        One tuple per row, in the order of ``columns``.

    Examples
    --------
    >>> t = SQLTable(("name", "salary"), [("Ann", "10"), ("Bo", "12")])
    >>> t("SELECT salary WHERE name = Bo"), t("SELECT age WHERE name = Bo")
    ('12', 'error: no column age')
    >>> t("SELECT salary WHERE name = Cy"), t("DROP TABLE")
    ('no rows', 'error: expected SELECT <column> WHERE <column> = <value>')
    """

    _QUERY = re.compile(r"^\s*SELECT\s+(\w+)\s+WHERE\s+(\w+)\s*=\s*(.+?)\s*$", re.I)

    def __init__(self, columns: tuple[str, ...], rows: list[tuple[str, ...]]) -> None:
        self.columns = columns
        self.rows = [dict(zip(columns, r, strict=False)) for r in rows]

    def __call__(self, query: str) -> str:
        m = self._QUERY.match(query)
        if m is None:
            return "error: expected SELECT <column> WHERE <column> = <value>"
        col, key, value = m.groups()
        for c in (col, key):
            if c not in self.columns:
                return f"error: no column {c}"
        found = [r[col] for r in self.rows if r[key] == value]
        return ", ".join(found) if found else "no rows"


@dataclass
class GridWorld:
    """A ``size`` x ``size`` maze; actions ``up down left right`` move one cell.

    Walls and the border block a move (the agent stays put). The observation reports the
    position, and ``goal`` once it is reached.

    >>> g = GridWorld(3, walls=frozenset({(0, 1)}), start=(0, 0), goal=(0, 2))
    >>> g("right"), g("down"), g("right"), g("right"), g("up")
    ('blocked at (0, 0)', 'at (1, 0)', 'at (1, 1)', 'at (1, 2)', 'goal at (0, 2)')
    >>> g("jump")
    'error: unknown move jump'
    """

    size: int
    walls: frozenset[tuple[int, int]]
    start: tuple[int, int]
    goal: tuple[int, int]

    MOVES: ClassVar[dict[str, tuple[int, int]]] = {
        "up": (-1, 0),
        "down": (1, 0),
        "left": (0, -1),
        "right": (0, 1),
    }

    def __post_init__(self) -> None:
        self.position = self.start

    def reset(self) -> tuple[int, int]:
        """Return to ``start``.

        Returns
        -------
        tuple of int
            The start cell, as ``(row, column)``.
        """
        self.position = self.start
        return self.position

    def neighbour(self, cell: tuple[int, int], move: str) -> tuple[int, int] | None:
        """The cell ``move`` leads to from ``cell``, or ``None`` if blocked.

        The agent does not move.

        Parameters
        ----------
        cell : tuple of int
            A cell, as ``(row, column)``.
        move : str
            ``"up"``, ``"down"``, ``"left"`` or ``"right"``.

        Returns
        -------
        tuple of int or None
            The next cell; ``None`` for a wall or the border.
        """
        dr, dc = self.MOVES[move]
        r, c = cell[0] + dr, cell[1] + dc
        if not (0 <= r < self.size and 0 <= c < self.size) or (r, c) in self.walls:
            return None
        return r, c

    def __call__(self, move: str) -> str:
        move = move.strip()
        if move not in self.MOVES:
            return f"error: unknown move {move}"
        nxt = self.neighbour(self.position, move)
        if nxt is None:
            return f"blocked at {self.position}"
        self.position = nxt
        return f"goal at {nxt}" if nxt == self.goal else f"at {nxt}"


class ToolBox:
    """Dispatch ``Tool[argument]`` actions to named tools.

    Parameters
    ----------
    tools : mapping of str to callable
        Each tool by name: a function from an argument string to an observation string.

    Examples
    --------
    >>> box = ToolBox({"Calculator": Calculator()})
    >>> box("Calculator[1+2]"), box("Search[x]"), box("hello")
    ('3', 'error: unknown tool Search', 'error: invalid action')
    """

    def __init__(self, tools: Mapping[str, Callable[[str], str]]) -> None:
        self.tools = dict(tools)
        self.calls = 0

    def __call__(self, action: str) -> str:
        self.calls += 1
        parsed = parse_action(action)
        if parsed is None:
            return "error: invalid action"
        name, arg = parsed
        if name not in self.tools:
            return f"error: unknown tool {name}"
        return self.tools[name](arg)


_NAMES = (
    "Ada", "Bram", "Cleo", "Dov", "Esme", "Finn", "Gita", "Hugo", "Ines", "Jude", "Kai",
    "Lena", "Milo", "Nora", "Otto", "Pia", "Quin", "Rosa", "Sami", "Tara", "Uri", "Vera",
    "Wes", "Xia", "Yuri", "Zoe",
)  # fmt: skip


@dataclass(frozen=True)
class Company:
    """A synthetic company: who manages whom, and everyone's salary.

    Attributes
    ----------
    names : tuple of str
        Employees; ``names[0]`` is the CEO.
    manager : dict of str to str
        ``manager[name]``; the CEO is absent.
    salary : dict of str to int
        ``salary[name]`` in thousands.
    """

    names: tuple[str, ...]
    manager: dict[str, str]
    salary: dict[str, int]

    def tools(self, missing: frozenset[str] = frozenset()) -> ToolBox:
        """A :class:`ToolBox` with ``Manager`` (a key-value store), ``Salary`` (a table)
        and ``Calculator``; salaries of the ``missing`` employees are left out.

        Parameters
        ----------
        missing : frozenset of str, optional
            Employees whose salary the table does not hold. Default: ``frozenset()``.

        Returns
        -------
        ToolBox
            A new set of tools over this company.
        """
        rows: list[tuple[str, ...]] = [
            (n, str(s)) for n, s in self.salary.items() if n not in missing
        ]
        return ToolBox(
            {
                "Manager": KeyValueStore(self.manager),
                "Salary": SQLTable(("name", "salary"), rows),
                "Calculator": Calculator(),
            }
        )


def random_company(n: int = 12, seed: int | np.random.Generator = 0) -> Company:
    """``n`` employees in a random tree under ``names[0]``, salaries 40-199.

    Parameters
    ----------
    n : int, default 12
        Number of employees, from 2 to 26.
    seed : int or numpy.random.Generator, default 0
        Seed of the names, the tree and the salaries.

    Returns
    -------
    Company
        The company.

    Examples
    --------
    >>> c = random_company(6, seed=1)
    >>> len(c.manager), all(m in c.names for m in c.manager.values())
    (5, True)
    """
    _validation.integer(n, "n", minimum=2)
    if n > len(_NAMES):
        raise ValueError(f"n must be at most {len(_NAMES)}")
    rng = as_rng(seed)
    names = tuple(_NAMES[i] for i in rng.permutation(len(_NAMES))[:n])
    manager = {names[i]: names[int(rng.integers(i))] for i in range(1, n)}
    salary = {nm: int(rng.integers(40, 200)) for nm in names}
    return Company(names, manager, salary)
