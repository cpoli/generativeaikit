"""Agents with simulated tools: ReAct, Reflexion, multi-agent debate and generative agents.

The policies here are *scripted*: each is a short, readable program that writes the
thoughts and actions an LLM agent would, so the experiments isolate the structural idea
of each paper (interleaving reasoning with tool calls, reflecting on failures, debating,
remembering) from the language model's skill. Tools are the simulated ones of
:mod:`generativeaikit.tools.systems.environments`; nothing a policy writes is executed (scope
rule D3).

References
----------
S. Yao et al., "ReAct: synergizing reasoning and acting in language models", *ICLR*, 2023
(arXiv:2210.03629, 2022).
N. Shinn, F. Cassano, A. Gopinath, K. Narasimhan and S. Yao, "Reflexion: language agents
with verbal reinforcement learning", *NeurIPS*, 2023 (arXiv:2303.11366).
Y. Du, S. Li, A. Torralba, J. B. Tenenbaum and I. Mordatch, "Improving factuality and
reasoning in language models through multiagent debate", *ICML*, 2024 (arXiv:2305.14325,
2023).
J. S. Park, J. C. O'Brien, C. J. Cai, M. R. Morris, P. Liang and M. S. Bernstein,
"Generative agents: interactive simulacra of human behavior", *UIST*, 2023
(arXiv:2304.03442).
"""

from __future__ import annotations

from collections import deque

import numpy as np

from generativeaikit import _validation
from generativeaikit.tools.core.base import (
    CompanyQuestion,
    DebateResult,
    DiffusionResult,
    FloatArray,
    MemoryRecord,
    ReflexionResult,
    Step,
    Trajectory,
)
from generativeaikit.tools.systems.environments import Company, GridWorld, ToolBox
from generativeaikit.tools.utils import as_rng, hash_embed

__all__ = [
    "MemoryStream",
    "ParametricMemory",
    "act_only",
    "chain_of_thought",
    "company_questions",
    "debate",
    "random_maze",
    "react",
    "react_then_cot",
    "reflexion",
    "village",
]


# --------------------------------------------------------------------------- ReAct


def company_questions(
    company: Company,
    n: int,
    lowercase: float = 0.3,
    seed: int | np.random.Generator = 0,
) -> tuple[CompanyQuestion, ...]:
    """``n`` questions "How much do X and their manager earn together?".

    A fraction ``lowercase`` of them writes ``X`` in lower case, which the case-sensitive
    tools do not find as written.

    Parameters
    ----------
    company : Company
        The company to ask about.
    n : int
        Number of questions, at least 1.
    lowercase : float, default 0.3
        Probability of a lower-case name, in ``[0, 1]``.
    seed : int or numpy.random.Generator, default 0
        Seed of the questions.

    Returns
    -------
    tuple of CompanyQuestion
        The questions with their answers.

    Examples
    --------
    >>> from generativeaikit.tools import random_company
    >>> qs = company_questions(random_company(6, seed=0), 3, lowercase=0.0, seed=0)
    >>> len(qs), qs[0].text.startswith("How much do ")
    (3, True)
    """
    _validation.integer(n, "n", minimum=1)
    _validation.probability(lowercase, "lowercase")
    rng = as_rng(seed)
    out = []
    for _ in range(n):
        x = company.names[int(rng.integers(1, len(company.names)))]
        total = company.salary[x] + company.salary[company.manager[x]]
        subject = x.lower() if rng.random() < lowercase else x
        text = f"How much do {subject} and their manager earn together?"
        out.append(CompanyQuestion(text, subject, str(total)))
    return tuple(out)


class ParametricMemory:
    """What a model "knows" without tools: each fact is right with probability ``p_know``.

    Unknown facts are hallucinated: a wrong manager, or a salary off by 1-30. Names are
    matched case-insensitively, as a language model would.

    Parameters
    ----------
    company : Company
        The facts to remember.
    p_know : float
        Probability that each fact is remembered correctly.
    seed : int or numpy.random.Generator
        Which facts are hallucinated, and how.

    Examples
    --------
    >>> from generativeaikit.tools import random_company
    >>> c = random_company(6, seed=0)
    >>> m = ParametricMemory(c, p_know=1.0)
    >>> x = c.names[1]
    >>> m.manager(x.lower()) == c.manager[x], m.salary(x) == c.salary[x]
    (True, True)
    """

    def __init__(
        self, company: Company, p_know: float = 0.5, seed: int | np.random.Generator = 0
    ) -> None:
        _validation.probability(p_know, "p_know")
        rng = as_rng(seed)
        self._manager: dict[str, str] = {}
        for x, boss in company.manager.items():
            others = [n for n in company.names if n not in (x, boss)]
            known = rng.random() < p_know
            self._manager[x] = boss if known else others[int(rng.integers(len(others)))]
        self._salary: dict[str, int] = {}
        for x, pay in company.salary.items():
            known = rng.random() < p_know
            off = int(rng.integers(1, 31)) * (1 if rng.random() < 0.5 else -1)
            self._salary[x] = pay if known else pay + off
        self._ceo = company.names[0]

    def manager(self, name: str) -> str:
        """The remembered manager of ``name`` (the CEO for anyone unknown).

        Parameters
        ----------
        name : str
            An employee, in any case.

        Returns
        -------
        str
            A name, right or hallucinated.
        """
        return self._manager.get(name.title(), self._ceo)

    def salary(self, name: str) -> int:
        """The remembered salary of ``name`` (0 for anyone unknown).

        Parameters
        ----------
        name : str
            An employee, in any case.

        Returns
        -------
        int
            A salary in thousands, right or hallucinated.
        """
        return self._salary.get(name.title(), 0)


class _OutOfSteps(Exception):
    pass


class _Episode:
    def __init__(self, question: CompanyQuestion, tools: ToolBox | None, max_steps: int):
        _validation.integer(max_steps, "max_steps", minimum=1)
        self.question, self.tools, self.max_steps = question, tools, max_steps
        self.steps: list[Step] = []

    def act(self, thought: str, action: str) -> str:
        if len(self.steps) >= self.max_steps:
            raise _OutOfSteps
        obs = self.tools(action) if self.tools is not None else ""
        self.steps.append(Step(thought, action, obs))
        return obs

    def finish(self, thought: str, answer: str | None) -> Trajectory:
        shown = "unknown" if answer is None else answer
        self.steps.append(Step(thought, f"Finish[{shown}]", ""))
        return self.result(answer)

    def result(self, answer: str | None) -> Trajectory:
        ok = answer == self.question.answer
        return Trajectory(self.question.text, tuple(self.steps), answer, ok)


def _salary_query(name: str) -> str:
    return f"Salary[SELECT salary WHERE name = {name}]"


def react(question: CompanyQuestion, tools: ToolBox, max_steps: int = 8) -> Trajectory:
    """Interleave a thought before every tool call, and use it to recover from errors.

    On ``not found`` the thought notes that names are capitalised and retries; on a
    missing salary it gives up honestly (``answer=None``) rather than guess.

    Parameters
    ----------
    question : CompanyQuestion
        The question to answer.
    tools : ToolBox
        The company's tools, from
        :meth:`~generativeaikit.tools.systems.environments.Company.tools`.
    max_steps : int, default 8
        Largest number of actions.

    Returns
    -------
    Trajectory
        The episode, with its thoughts.

    Examples
    --------
    >>> from generativeaikit.tools import random_company
    >>> c = random_company(6, seed=0)
    >>> q = company_questions(c, 1, lowercase=1.0, seed=0)[0]
    >>> t = react(q, c.tools())
    >>> t.success, len(t.steps)
    (True, 6)
    """
    ep = _Episode(question, tools, max_steps)
    try:
        name = question.subject
        boss = ep.act(f"I need to find who manages {name}.", f"Manager[{name}]")
        if boss.startswith("not found"):
            name = name.title()
            thought = f"Not found; names are capitalised, so I will try {name}."
            boss = ep.act(thought, f"Manager[{name}]")
            if boss.startswith("not found"):
                return ep.finish(f"{name} is not in the company records.", None)
        pays = []
        for who in (name, boss):
            obs = ep.act(f"Now I need what {who} earns.", _salary_query(who))
            if obs == "no rows":
                return ep.finish(f"The table has no salary for {who}; I cannot answer.", None)
            pays.append(obs)
        total = ep.act(f"Add {pays[0]} and {pays[1]}.", f"Calculator[{pays[0]} + {pays[1]}]")
        return ep.finish(f"So together they earn {total}.", total)
    except _OutOfSteps:
        return ep.result(None)


def act_only(question: CompanyQuestion, tools: ToolBox, max_steps: int = 8) -> Trajectory:
    """The same tool calls with no thoughts, so an error observation is never reasoned
    about: the policy repeats the failing action until its budget runs out.

    Parameters
    ----------
    question : CompanyQuestion
        The question to answer.
    tools : ToolBox
        The company's tools, from
        :meth:`~generativeaikit.tools.systems.environments.Company.tools`.
    max_steps : int, default 8
        Largest number of actions.

    Returns
    -------
    Trajectory
        The episode; every thought is empty.

    Examples
    --------
    >>> from generativeaikit.tools import random_company
    >>> c = random_company(6, seed=0)
    >>> q = company_questions(c, 1, lowercase=1.0, seed=0)[0]
    >>> t = act_only(q, c.tools(), max_steps=4)
    >>> t.answer is None, {s.action for s in t.steps} == {f"Manager[{q.subject}]"}
    (True, True)
    """
    ep = _Episode(question, tools, max_steps)
    try:
        boss = ep.act("", f"Manager[{question.subject}]")
        while boss.startswith("not found"):
            boss = ep.act("", f"Manager[{question.subject}]")
        pays = []
        for who in (question.subject, boss):
            obs = ep.act("", _salary_query(who))
            while obs == "no rows":
                obs = ep.act("", _salary_query(who))
            pays.append(obs)
        total = ep.act("", f"Calculator[{pays[0]} + {pays[1]}]")
        return ep.finish("", total)
    except _OutOfSteps:
        return ep.result(None)


def chain_of_thought(question: CompanyQuestion, memory: ParametricMemory) -> Trajectory:
    """Reason from parametric memory alone: no tools, so no grounding against them.

    Parameters
    ----------
    question : CompanyQuestion
        The question to answer.
    memory : ParametricMemory
        What the model believes.

    Returns
    -------
    Trajectory
        The episode, without observations from any tool.

    Examples
    --------
    >>> from generativeaikit.tools import random_company
    >>> c = random_company(6, seed=0)
    >>> q = company_questions(c, 1, seed=0)[0]
    >>> chain_of_thought(q, ParametricMemory(c, p_know=1.0)).success
    True
    """
    ep = _Episode(question, None, 1)
    x = question.subject
    boss = memory.manager(x)
    a, b = memory.salary(x), memory.salary(boss)
    thought = f"{x} reports to {boss}; {x} earns {a} and {boss} earns {b}, so {a + b}."
    return ep.finish(thought, str(a + b))


def react_then_cot(
    question: CompanyQuestion, tools: ToolBox, memory: ParametricMemory, max_steps: int = 8
) -> Trajectory:
    """ReAct, backing off to chain of thought when it ends without an answer.

    The ReAct paper's best prompting combination: tools where they work, internal
    knowledge where they do not.

    Parameters
    ----------
    question : CompanyQuestion
        The question to answer.
    tools : ToolBox
        The company's tools, from
        :meth:`~generativeaikit.tools.systems.environments.Company.tools`.
    memory : ParametricMemory
        What the model believes; read only when the tools give no answer.
    max_steps : int, default 8
        Largest number of tool actions.

    Returns
    -------
    Trajectory
        The ReAct episode if it answered, else the chain of thought.

    Examples
    --------
    >>> from generativeaikit.tools import random_company
    >>> c = random_company(6, seed=0)
    >>> q = company_questions(c, 1, lowercase=0.0, seed=0)[0]
    >>> tools = c.tools(missing=frozenset(c.names))
    >>> react_then_cot(q, tools, ParametricMemory(c, p_know=1.0)).success
    True
    """
    t = react(question, tools, max_steps)
    if t.answer is not None:
        return t
    c = chain_of_thought(question, memory)
    return Trajectory(t.question, t.steps + c.steps, c.answer, c.success)


# --------------------------------------------------------------------------- Reflexion


def random_maze(
    size: int = 6, wall_fraction: float = 0.3, seed: int | np.random.Generator = 0
) -> GridWorld:
    """A solvable maze from ``(0, 0)`` to the opposite corner with random walls.

    Parameters
    ----------
    size : int, default 6
        Cells per side, at least 2.
    wall_fraction : float, default 0.3
        Probability that a cell is a wall, in ``[0, 1]``.
    seed : int or numpy.random.Generator, default 0
        Seed of the walls.

    Returns
    -------
    GridWorld
        The maze, with the agent at the start.

    Examples
    --------
    >>> g = random_maze(5, 0.3, seed=0)
    >>> g.start, g.goal, g.start in g.walls
    ((0, 0), (4, 4), False)
    """
    _validation.integer(size, "size", minimum=2)
    _validation.probability(wall_fraction, "wall_fraction")
    rng = as_rng(seed)
    start, goal = (0, 0), (size - 1, size - 1)
    while True:
        cells = rng.random((size, size)) < wall_fraction
        walls = frozenset((r, c) for r in range(size) for c in range(size) if cells[r, c]) - {
            start,
            goal,
        }
        g = GridWorld(size, walls, start, goal)
        seen, todo = {start}, deque([start])
        while todo:
            cell = todo.popleft()
            for m in GridWorld.MOVES:
                nxt = g.neighbour(cell, m)
                if nxt is not None and nxt not in seen:
                    seen.add(nxt)
                    todo.append(nxt)
        if goal in seen:
            return g


_BACK = {"up": "down", "down": "up", "left": "right", "right": "left"}


def _maze_trial(
    env: GridWorld,
    avoid: set[tuple[int, int]],
    max_steps: int,
    epsilon: float,
    rng: np.random.Generator,
) -> tuple[bool, set[tuple[int, int]]]:
    """Depth-first search by tool calls, greedy towards the goal; returns the dead ends."""
    env.reset()
    path, closed = [env.start], {env.start} | avoid
    dead: set[tuple[int, int]] = set()
    tried: dict[tuple[int, int], set[str]] = {}
    for _ in range(max_steps):
        cell = path[-1]
        options = []
        for m, (dr, dc) in GridWorld.MOVES.items():
            r, c = cell[0] + dr, cell[1] + dc
            if m in tried.setdefault(cell, set()) or (r, c) in closed:
                continue
            if 0 <= r < env.size and 0 <= c < env.size:
                gap = abs(env.goal[0] - r) + abs(env.goal[1] - c)
                options.append((gap + rng.random() * 0.5, m, (r, c)))
        if options:
            options.sort()
            pick = int(rng.integers(len(options))) if rng.random() < epsilon else 0
            _, m, target = options[pick]
            tried[cell].add(m)
            obs = env(m)
            closed.add(target)
            if obs.startswith("goal"):
                return True, dead
            if not obs.startswith("blocked"):
                path.append(target)
        elif len(path) > 1:
            dead.add(path.pop())
            prev = path[-1]
            move = next(m for m in GridWorld.MOVES if env.neighbour(prev, m) == cell)
            env(_BACK[move])
        else:
            break
    return False, dead


def reflexion(
    mazes: list[GridWorld],
    trials: int = 6,
    max_steps: int = 30,
    memory: int = 3,
    epsilon: float = 0.2,
    seed: int | np.random.Generator = 0,
) -> ReflexionResult:
    """Retry each maze, carrying verbal reflections on past failures between trials.

    After a failed trial the agent writes "dead ends at ..." listing the cells it had to
    back out of; the next trial avoids every cell named in the last ``memory``
    reflections. ``memory=0`` is the retry-only baseline (the policy is still stochastic,
    so retries alone sometimes succeed).

    Parameters
    ----------
    mazes : list of GridWorld
        The tasks, such as :func:`random_maze`.
    trials : int, default 6
        Attempts per maze, at least 1.
    max_steps : int, default 30
        Moves per attempt.
    memory : int, default 3
        Reflections the agent can reread, non-negative.
    epsilon : float, default 0.2
        Probability of a random move, in ``[0, 1]``.
    seed : int or numpy.random.Generator, default 0
        Seed of the policy.

    Returns
    -------
    ReflexionResult
        The success of every trial and the reflections written.

    Examples
    --------
    >>> mazes = [random_maze(5, 0.3, seed=s) for s in range(3)]
    >>> r = reflexion(mazes, trials=3, max_steps=40)
    >>> r.success.shape, len(r.reflections)
    ((3, 3), 3)
    """
    _validation.integer(trials, "trials", minimum=1)
    _validation.integer(memory, "memory", minimum=0)
    _validation.probability(epsilon, "epsilon")
    streams = as_rng(seed).integers(2**31, size=len(mazes))
    success = np.zeros((len(mazes), trials), dtype=bool)
    texts: list[tuple[str, ...]] = []
    for i, env in enumerate(mazes):
        rng = np.random.default_rng(int(streams[i]))
        notes: list[set[tuple[int, int]]] = []
        written: list[str] = []
        for t in range(trials):
            avoid = set().union(*notes[len(notes) - memory :]) if memory else set()
            ok, dead = _maze_trial(env, avoid, max_steps, epsilon, rng)
            success[i, t] = ok
            if ok:
                break
            notes.append(dead)
            written.append(f"Trial {t + 1} failed; dead ends at {sorted(dead)}.")
        success[i, t:] = success[i, t]
        texts.append(tuple(written))
    return ReflexionResult(success, tuple(texts))


# --------------------------------------------------------------------------- debate


def debate(
    agents: int = 3,
    questions: int = 200,
    rounds: int = 2,
    p_correct: float = 0.6,
    options: int = 5,
    verify: float = 0.5,
    correlation: float = 0.0,
    seed: int | np.random.Generator = 0,
) -> DebateResult:
    """Simulated multi-agent debate on multiple-choice questions.

    Round 0: each agent is right with ``p_correct``; a wrong agent picks the question's
    shared "trap" answer with probability ``correlation``, else a random wrong one. Each
    later round, an agent who reads a correct answer (a peer's or its own) recognises it
    with probability ``verify`` (a correct argument is checkable); otherwise it moves to
    the plurality, keeping its own answer on a tie.

    Parameters
    ----------
    agents : int, default 3
        Number of agents, at least 1.
    questions : int, default 200
        Number of questions, at least 1.
    rounds : int, default 2
        Debate rounds after the independent answers, non-negative.
    p_correct : float, default 0.6
        Probability that an independent answer is right.
    options : int, default 5
        Choices per question, at least 2.
    verify : float, default 0.5
        Probability of recognising a correct answer.
    correlation : float, default 0.0
        Probability that a wrong agent falls for the shared trap.
    seed : int or numpy.random.Generator, default 0
        Seed of the simulation.

    Returns
    -------
    DebateResult
        The answers of every round and the truth.

    Examples
    --------
    >>> r = debate(3, 100, 2, p_correct=1.0)
    >>> r.accuracy.tolist()
    [1.0, 1.0, 1.0]
    """
    for v, name in ((agents, "agents"), (questions, "questions"), (options, "options")):
        _validation.integer(v, name, minimum=2 if name == "options" else 1)
    _validation.integer(rounds, "rounds", minimum=0)
    for pv, name in ((p_correct, "p_correct"), (verify, "verify"), (correlation, "correlation")):
        _validation.probability(pv, name)
    rng = as_rng(seed)
    truth = rng.integers(options, size=questions)
    trap = (truth + rng.integers(1, options, size=questions)) % options
    rand_wrong = (truth + rng.integers(1, options, size=(agents, questions))) % options
    use_trap = rng.random((agents, questions)) < correlation
    wrong = np.where(use_trap, trap, rand_wrong)
    first = np.where(rng.random((agents, questions)) < p_correct, truth, wrong)
    history = [first]
    for _ in range(rounds):
        cur = history[-1]
        nxt = cur.copy()
        checks = rng.random((agents, questions)) < verify
        for q in range(questions):
            counts = np.bincount(cur[:, q], minlength=options)
            top = np.flatnonzero(counts == np.max(counts))
            seen_right = bool(np.any(cur[:, q] == truth[q]))
            for a in range(agents):
                if checks[a, q] and seen_right:
                    nxt[a, q] = truth[q]
                elif cur[a, q] not in top:
                    nxt[a, q] = top[0]
        history.append(nxt)
    return DebateResult(np.stack(history).astype(np.int64), truth.astype(np.int64))


# --------------------------------------------------------------------------- memory


class MemoryStream:
    """A generative agent's memory: records scored by recency, importance and relevance.

    ``score = a * recency + b * importance + c * relevance``, each min-max normalised over
    the stream; recency is ``decay ** (now - time)``, relevance the cosine of hashed
    bag-of-words vectors (standing in for the paper's text embeddings). When the
    importance of new records reaches ``reflect_threshold``, a *reflection* is
    written from the three most important of them; a template stands in for the LLM's
    summary.

    Parameters
    ----------
    decay : float, default 0.995
        Recency factor per unit of time, in ``[0, 1]``.
    weights : tuple of float, optional
        Weights ``a``, ``b`` and ``c`` of recency, importance and relevance.
        Default: ``(1.0, 1.0, 1.0)``.
    reflect_threshold : float, optional
        Summed importance that triggers a reflection. Default: never reflect.
    dim : int, default 256
        Width of the hashed vectors.

    Examples
    --------
    >>> s = MemoryStream()
    >>> s.add(0, "the bakery opens at nine", 2)
    >>> s.add(5, "a fire broke out at the mill", 9)
    >>> s.add(6, "ate an apple", 1)
    >>> [r.text for r in s.retrieve("when does the bakery open", now=6, k=1)]
    ['a fire broke out at the mill']
    >>> s.weights = (0.0, 0.0, 1.0)  # relevance only
    >>> [r.text for r in s.retrieve("when does the bakery open", now=6, k=1)]
    ['the bakery opens at nine']
    """

    def __init__(
        self,
        decay: float = 0.995,
        weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
        reflect_threshold: float | None = None,
        dim: int = 256,
    ) -> None:
        _validation.probability(decay, "decay")
        self.decay, self.weights, self.dim = decay, weights, dim
        self.reflect_threshold = reflect_threshold
        self.records: list[MemoryRecord] = []
        self._vectors: list[FloatArray] = []
        self._pending: list[MemoryRecord] = []

    def __len__(self) -> int:
        return len(self.records)

    def add(self, time: int, text: str, importance: float, kind: str = "observation") -> None:
        """Append a record, then a reflection if the importance threshold is reached.

        Parameters
        ----------
        time : int
            When it happened, in the unit of ``decay``.
        text : str
            What happened.
        importance : float
            How much it matters; the paper uses 1 to 10.
        kind : str, default "observation"
            ``"observation"`` or ``"reflection"``; only observations count towards the
            threshold.
        """
        rec = MemoryRecord(time, text, float(importance), kind)
        self.records.append(rec)
        self._vectors.append(hash_embed([text], self.dim)[0])
        if kind != "observation" or self.reflect_threshold is None:
            return
        self._pending.append(rec)
        if sum(r.importance for r in self._pending) >= self.reflect_threshold:
            top = sorted(self._pending, key=lambda r: -r.importance)[:3]
            summary = "reflection: " + "; ".join(r.text for r in top)
            self._pending = []
            self.add(time, summary, float(np.mean([r.importance for r in top])), "reflection")

    def scores(self, query: str, now: int) -> FloatArray:
        """The retrieval score of every record for ``query`` at time ``now``.

        Parameters
        ----------
        query : str
            What the agent is thinking about.
        now : int
            The current time.

        Returns
        -------
        ndarray
            One score per record, in the order they were added.
        """

        def unit(v: FloatArray) -> FloatArray:
            span = np.max(v) - np.min(v)
            out: FloatArray = (v - np.min(v)) / span if span > 0 else np.zeros_like(v)
            return out

        times = np.array([r.time for r in self.records], dtype=float)
        imp = np.array([r.importance for r in self.records])
        rel = np.array(self._vectors) @ hash_embed([query], self.dim)[0]
        a, b, c = self.weights
        out: FloatArray = a * unit(self.decay ** (now - times)) + b * unit(imp) + c * unit(rel)
        return out

    def retrieve(self, query: str, now: int, k: int = 3) -> list[MemoryRecord]:
        """The ``k`` best-scoring records, best first (ties: most recent).

        Reading a record does not refresh its recency.

        Parameters
        ----------
        query : str
            What the agent is thinking about.
        now : int
            The current time.
        k : int, default 3
            Records to return, at least 1.

        Returns
        -------
        list of MemoryRecord
            At most ``k`` records; empty for an empty stream.
        """
        _validation.integer(k, "k", minimum=1)
        if not self.records:
            return []
        s = self.scores(query, now)
        order = sorted(range(len(s)), key=lambda i: (-s[i], -i))[:k]
        return [self.records[i] for i in order]


_FILLER = ("a cat", "the rain", "a cart", "the baker", "some birds", "the river", "a fox")
_NEWS = "there is a party event at the cafe this week and everyone is invited"
_QUERY = "is there any event this week"


def village(
    agents: int = 12,
    steps: int = 30,
    k: int = 2,
    weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
    seed: int | np.random.Generator = 0,
) -> DiffusionResult:
    """Information diffusion among generative agents, after Park et al.'s party.

    At time 0, agent 0 learns of a party (importance 8). Every step each agent observes
    some low-importance filler, then agents pair up at random and each tells the other
    its ``k`` best memories for the query "is there any event this week"; the listener
    stores them. At the end, an agent *attends* if the news is among its top ``k``.

    Parameters
    ----------
    agents : int, default 12
        Number of agents, at least 2.
    steps : int, default 30
        Number of time steps, at least 1.
    k : int, default 2
        Memories told per conversation, at least 1.
    weights : tuple of float, optional
        Retrieval weights of every :class:`MemoryStream`. Default: ``(1.0, 1.0, 1.0)``.
    seed : int or numpy.random.Generator, default 0
        Seed of the simulation.

    Returns
    -------
    DiffusionResult
        The fraction that heard the news after each step, and the fraction that attended.

    Examples
    --------
    >>> r = village(6, 10, seed=0)
    >>> r.aware.shape, bool(r.aware[0] == 1 / 6)
    ((11,), True)
    """
    _validation.integer(agents, "agents", minimum=2)
    _validation.integer(steps, "steps", minimum=1)
    rng = as_rng(seed)
    streams = [MemoryStream(weights=weights) for _ in range(agents)]
    streams[0].add(0, _NEWS, 8)

    def aware() -> float:
        return float(np.mean([any(r.text == _NEWS for r in s.records) for s in streams]))

    curve = [aware()]
    for t in range(1, steps + 1):
        for i, s in enumerate(streams):
            thing = _FILLER[int(rng.integers(len(_FILLER)))]
            s.add(t, f"agent {i} saw {thing}", float(rng.integers(1, 4)))
        order = rng.permutation(agents)
        for a, b in zip(order[::2], order[1::2], strict=False):
            told = {
                int(a): streams[b].retrieve(_QUERY, t, k),
                int(b): streams[a].retrieve(_QUERY, t, k),
            }
            for listener, recs in told.items():
                for r in recs:
                    streams[listener].add(t, r.text, r.importance)
        curve.append(aware())
    attended = np.mean(
        [any(r.text == _NEWS for r in s.retrieve(_QUERY, steps, k)) for s in streams]
    )
    return DiffusionResult(np.array(curve), float(attended))
