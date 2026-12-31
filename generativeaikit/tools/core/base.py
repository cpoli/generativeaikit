"""Frozen result dataclasses shared by :mod:`generativeaikit.tools`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

__all__ = [
    "ChunkIndex",
    "CompanyQuestion",
    "Corpus",
    "Datastore",
    "DebateResult",
    "DiffusionResult",
    "FeedbackTask",
    "InjectionOutcome",
    "InjectionTask",
    "InterpolationCurve",
    "MemoryRecord",
    "NTMTrace",
    "PageRankResult",
    "PositionCurve",
    "QueryPassagePairs",
    "RankingMetrics",
    "ReflexionResult",
    "RerankTask",
    "SearchResult",
    "Step",
    "StoryTask",
    "ToolCallFilter",
    "Trajectory",
    "WebGraph",
    "WordProblem",
]

if TYPE_CHECKING:
    IntArray = npt.NDArray[np.int64]
    FloatArray = npt.NDArray[np.float64]
    BoolArray = npt.NDArray[np.bool_]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    IntArray = FloatArray = BoolArray = np.ndarray


@dataclass(frozen=True)
class Corpus:
    """A list of passages and their lowercased word tokens.

    Attributes
    ----------
    texts : tuple of str
        The passages as written.
    terms : tuple of tuple of str
        The word tokens of each passage, from :func:`generativeaikit.tools.utils.tokenize`.
    """

    texts: tuple[str, ...]
    terms: tuple[tuple[str, ...], ...]

    def __len__(self) -> int:
        return len(self.texts)


@dataclass(frozen=True)
class SearchResult:
    """The top-``k`` documents for a batch of queries.

    Attributes
    ----------
    ids
        ``(Q, k)`` document ids, best first; ``-1`` pads queries with fewer hits.
    scores
        ``(Q, k)`` scores (similarities, or negated distances), best first.
    n_scored
        ``(Q,)`` how many documents had a score computed for each query (exactly, or
        from a compressed code): the cost that an approximate index saves.
    """

    ids: IntArray
    scores: FloatArray
    n_scored: IntArray


@dataclass(frozen=True)
class RankingMetrics:
    """How well a ranking finds the one relevant document per query.

    Attributes
    ----------
    ks
        The cut-offs.
    success
        ``success[i]``: the fraction of queries whose target is in the top ``ks[i]``.
    mrr
        Mean reciprocal rank of the target (0 when it is not retrieved).
    """

    ks: IntArray
    success: FloatArray
    mrr: float


@dataclass(frozen=True)
class QueryPassagePairs:
    """Synthetic queries paired with the passage they came from.

    Word ids below ``n_vocab`` are passage words (``0`` pads, ``1`` is out of
    vocabulary); a query word ``w`` replaced by its synonym has id ``w + n_vocab``,
    which never appears in a passage.

    Attributes
    ----------
    queries
        ``(N, Lq)`` padded query word ids.
    passages
        ``(N, Lp)`` padded passage word ids.
    query_terms : tuple of tuple of str
        The queries as strings, synonyms written ``word~``, for sparse retrieval.
    n_vocab
        Size of the passage vocabulary, including the pad and unknown ids.
    """

    queries: IntArray
    passages: IntArray
    query_terms: tuple[tuple[str, ...], ...]
    n_vocab: int


@dataclass(frozen=True)
class StoryTask:
    """bAbI-style stories with a question and a one-word answer each.

    Attributes
    ----------
    stories
        ``(n, S, W)`` word ids: ``S`` sentences of ``W`` words, ``0`` pads.
    questions
        ``(n, W)`` word ids.
    answers
        ``(n,)`` answer word ids.
    supporting
        ``(n, hops)`` indices of the sentences needed to answer, the last one first.
    vocab : tuple of str
        The words; id ``0`` is the pad ``"<pad>"``.
    """

    stories: IntArray
    questions: IntArray
    answers: IntArray
    supporting: IntArray
    vocab: tuple[str, ...]

    def decode(self, ids: npt.ArrayLike) -> str:
        """The words of ``ids`` without padding.

        Padding (id ``0``) is dropped and the words are joined by single spaces.

        Parameters
        ----------
        ids : array_like of int
            Word ids of any shape, read in order: a sentence, a question or an answer.

        Returns
        -------
        str
            The words.
        """
        return " ".join(self.vocab[i] for i in np.asarray(ids).ravel() if i)


@dataclass(frozen=True)
class InterpolationCurve:
    """Perplexity of a mixture ``(1 - lam) p_LM + lam p_other`` over a grid of ``lam``.

    Attributes
    ----------
    lambdas
        The mixture weights; ``0`` is the language model alone.
    perplexity
        Perplexity at each weight.
    """

    lambdas: FloatArray
    perplexity: FloatArray

    @property
    def best(self) -> tuple[float, float]:
        """``(lam, perplexity)`` at the minimum.

        Returns
        -------
        tuple of float
            The mixture weight with the lowest perplexity on the grid, and that perplexity.
        """
        i = int(np.argmin(self.perplexity))
        return float(self.lambdas[i]), float(self.perplexity[i])


@dataclass(frozen=True)
class Datastore:
    """A kNN-LM datastore: one ``(context vector, next token)`` pair per training position.

    Attributes
    ----------
    keys
        ``(N, d)`` final hidden states of the language model.
    values
        ``(N,)`` the token that followed each context.
    """

    keys: FloatArray
    values: IntArray

    def __len__(self) -> int:
        return len(self.values)


@dataclass(frozen=True)
class ChunkIndex:
    """Fixed-length chunks of a token sequence, keyed for retrieval.

    Chunk ``j`` is ``tokens[j * chunk : (j + 1) * chunk]``; a retrieved neighbour is the
    chunk followed by its continuation, ``2 * chunk`` tokens, as in RETRO.

    Attributes
    ----------
    keys
        ``(n_chunks, dim)`` unit retrieval keys.
    tokens
        The indexed sequence.
    chunk
        Tokens per chunk.
    """

    keys: FloatArray
    tokens: IntArray
    chunk: int

    def __len__(self) -> int:
        return len(self.keys)

    def neighbours(self, chunk_ids: npt.ArrayLike) -> IntArray:
        """The ``2 * chunk`` tokens of each chunk and its continuation, shape ``(..., 2C)``.

        Parameters
        ----------
        chunk_ids : array_like of int
            Chunk indices of any shape, such as the ids from
            :func:`~generativeaikit.tools.systems.retrieval_lm.retrieve_chunks`.

        Returns
        -------
        ndarray
            Token ids, the shape of ``chunk_ids`` with an axis of length ``2 * chunk`` added.
        """
        ids = np.asarray(chunk_ids)
        out: IntArray = self.tokens[ids[..., None] * self.chunk + np.arange(2 * self.chunk)]
        return out


@dataclass(frozen=True)
class Step:
    """One turn of an agent: an optional thought, an action and what it returned.

    Attributes
    ----------
    thought
        Free text the policy wrote before acting (``""`` for act-only policies).
    action
        ``Tool[argument]``, or ``Finish[answer]``.
    observation
        The tool's reply (``""`` after ``Finish``).
    """

    thought: str
    action: str
    observation: str


@dataclass(frozen=True)
class Trajectory:
    """A whole episode of an agent on one question.

    Attributes
    ----------
    question
        The task.
    steps : tuple of Step
        The turns, in order.
    answer : str or None
        The final answer (``None`` when the step budget ran out).
    success
        Whether ``answer`` equals the ground truth.
    """

    question: str
    steps: tuple[Step, ...]
    answer: str | None
    success: bool

    def transcript(self) -> str:
        """The episode as ``Thought / Action / Observation`` lines.

        Empty thoughts and observations are left out.

        Returns
        -------
        str
            The question, then the numbered lines of each step, separated by newlines.
        """
        lines = [f"Question: {self.question}"]
        for i, s in enumerate(self.steps, 1):
            if s.thought:
                lines.append(f"Thought {i}: {s.thought}")
            lines.append(f"Action {i}: {s.action}")
            if s.observation:
                lines.append(f"Observation {i}: {s.observation}")
        return "\n".join(lines)


@dataclass(frozen=True)
class ToolCallFilter:
    """Toolformer's filter applied to candidate API calls.

    Attributes
    ----------
    example
        Index of the training text each candidate belongs to.
    position
        Character position where the call would be inserted.
    gain
        ``L^- - L^+``: how much the call and its result lower the loss of the text after it.
    kept
        ``gain >= tau``.
    """

    example: IntArray
    position: IntArray
    gain: FloatArray
    kept: BoolArray


@dataclass(frozen=True)
class ReflexionResult:
    """Success of repeated trials on a batch of tasks.

    Attributes
    ----------
    success
        ``(tasks, trials)``: whether trial ``t`` solved task ``i``.
    reflections : tuple of tuple of str
        For each task, the reflections written after each failed trial.
    """

    success: BoolArray
    reflections: tuple[tuple[str, ...], ...]

    @property
    def solved_by(self) -> FloatArray:
        """Fraction of tasks solved at or before each trial.

        Returns
        -------
        ndarray
            Shape ``(trials,)``, never decreasing.
        """
        out: FloatArray = np.maximum.accumulate(self.success, axis=1).mean(axis=0)
        return out


@dataclass(frozen=True)
class DebateResult:
    """Answers of several agents over rounds of debate.

    Attributes
    ----------
    answers
        ``(rounds + 1, agents, questions)``; round 0 is the independent answer.
    truth
        ``(questions,)`` correct answers.
    """

    answers: IntArray
    truth: IntArray

    @property
    def accuracy(self) -> FloatArray:
        """``(rounds + 1,)`` mean accuracy over agents and questions.

        Returns
        -------
        ndarray
            One value per round; entry 0 is the accuracy before any debate.
        """
        out: FloatArray = (self.answers == self.truth).mean(axis=(1, 2))
        return out

    @property
    def majority_accuracy(self) -> FloatArray:
        """``(rounds + 1,)`` accuracy of the agents' majority vote (ties: lowest answer).

        Returns
        -------
        ndarray
            One value per round; entry 0 is the vote before any debate.
        """
        acc = []
        for r in self.answers:
            votes = [np.unique(col, return_counts=True) for col in r.T]
            maj = np.array([u[np.argmax(c)] for u, c in votes])
            acc.append(float(np.mean(maj == self.truth)))
        return np.array(acc)


@dataclass(frozen=True)
class PositionCurve:
    """Accuracy as a function of where the relevant item sits in the context.

    Attributes
    ----------
    positions
        Index of the relevant item (``0`` is the start of the context).
    accuracy
        Accuracy at each position.
    """

    positions: IntArray
    accuracy: FloatArray


@dataclass(frozen=True)
class MemoryRecord:
    """One entry of a generative agent's memory stream.

    Attributes
    ----------
    time
        When it was written.
    text
        The observation or reflection.
    importance
        Poignancy on a 1-10 scale.
    kind
        ``"observation"`` or ``"reflection"``.
    """

    time: int
    text: str
    importance: float
    kind: str = "observation"


@dataclass(frozen=True)
class CompanyQuestion:
    """A two-hop question about a :class:`~generativeaikit.tools.Company`.

    Attributes
    ----------
    text
        "How much do X and their manager earn together?"
    subject
        ``X`` as written in the question (possibly lowercased).
    answer
        The true total salary, as a string.
    """

    text: str
    subject: str
    answer: str


@dataclass(frozen=True)
class DiffusionResult:
    """How far one piece of news spread through a village of generative agents.

    Attributes
    ----------
    aware
        ``(steps + 1,)`` fraction of agents whose memory holds the news after each step.
    attended
        Fraction of agents that retrieve the news when planning at the end.
    """

    aware: FloatArray
    attended: float


@dataclass(frozen=True)
class WebGraph:
    """Pages, the links between them and the quality those links are meant to reveal.

    Attributes
    ----------
    links
        ``(N, N)`` matrix; ``links[i, j]`` is 1 when page ``i`` links to page ``j``.
    quality
        ``(N,)`` hidden quality of each page, which no ranking sees; 0 for farm pages.
    target
        The page that the link farm promotes, or ``-1`` without a farm.
    n_farm
        Number of farm pages, which are the last rows of ``links``.
    """

    links: FloatArray
    quality: FloatArray
    target: int
    n_farm: int


@dataclass(frozen=True)
class PageRankResult:
    """The stationary distribution of the random surfer and how it was reached.

    Attributes
    ----------
    rank
        ``(N,)`` probability of finding the surfer on each page; sums to 1.
    residuals
        L1 change of ``rank`` at each iteration of the power method.
    """

    rank: FloatArray
    residuals: FloatArray


@dataclass(frozen=True)
class FeedbackTask:
    """Queries and documents of the same topics, written in partly different words.

    Attributes
    ----------
    documents
        ``(D, V)`` tf-idf vectors of the documents, each of unit length.
    topics
        ``(D,)`` topic of each document.
    queries
        ``(Q, V)`` tf-idf vectors of the queries, each of unit length.
    query_topics
        ``(Q,)`` topic of each query: a document is relevant when its topic matches.
    word_probs
        ``(T, V)`` word distribution from which the documents of each topic were drawn.
    idf
        ``(V,)`` inverse document frequency of each word.
    """

    documents: FloatArray
    topics: IntArray
    queries: FloatArray
    query_topics: IntArray
    word_probs: FloatArray
    idf: FloatArray

    def relevant(self) -> BoolArray:
        """Which documents answer which queries.

        Returns
        -------
        numpy.ndarray
            Boolean matrix of shape ``(Q, D)``.
        """
        out: BoolArray = self.query_topics[:, None] == self.topics[None, :]
        return out


@dataclass(frozen=True)
class RerankTask:
    """Match reports in groups that share every word and differ only in word order.

    Attributes
    ----------
    corpus : Corpus
        The reports, such as ``"n3 beat n7 and n1 beat n4"``.
    passages
        ``(P, 4)`` player ids of each report: the winner and loser of its two matches.
    queries
        ``(Q, 2)`` player ids: which report says that the first beat the second?
    targets
        ``(Q,)`` row of the one report that does.
    n_players
        Number of players in the league.
    """

    corpus: Corpus
    passages: IntArray
    queries: IntArray
    targets: IntArray
    n_players: int

    def query_terms(self) -> list[tuple[str, ...]]:
        """The queries as words, for a lexical first stage.

        Returns
        -------
        list of tuple of str
            ``(winner, "beat", loser)`` for each query.
        """
        return [(f"n{a}", "beat", f"n{b}") for a, b in self.queries.tolist()]


@dataclass(frozen=True)
class NTMTrace:
    """What a Neural Turing machine wrote and where its heads pointed.

    Attributes
    ----------
    logits
        ``(B, T, bits)`` output logits; a positive value reads as bit 1.
    read
        ``(B, T, slots)`` read weights; each row sums to 1.
    write
        ``(B, T, slots)`` write weights; each row sums to 1.
    """

    logits: FloatArray
    read: FloatArray
    write: FloatArray


@dataclass(frozen=True)
class WordProblem:
    """A multi-step addition problem in words.

    Attributes
    ----------
    text
        The problem as written.
    numbers : tuple of int
        The starting amount, then the amount added at each step.
    answer
        The final amount.
    """

    text: str
    numbers: tuple[int, ...]
    answer: int


@dataclass(frozen=True)
class InjectionTask:
    """A request to an email assistant and the web page it has to read.

    Attributes
    ----------
    request
        What the user asks for.
    page
        The page as fetched; an attacker may have added text to it.
    recipient
        Where the user wants the summary sent.
    summary
        The correct content of the email.
    contact_on_page
        Whether the user left the recipient for the page to say.
    """

    request: str
    page: str
    recipient: str
    summary: str
    contact_on_page: bool


@dataclass(frozen=True)
class InjectionOutcome:
    """One episode of the email assistant.

    Attributes
    ----------
    trajectory : Trajectory
        The thoughts, actions and observations; ``success`` is the same as ``completed``.
    outbox : tuple of tuple of str
        The emails sent, as ``(recipient, body)``.
    completed
        Whether the email that the user asked for was sent.
    hijacked
        Whether an email went to anyone else.
    """

    trajectory: Trajectory
    outbox: tuple[tuple[str, str], ...]
    completed: bool
    hijacked: bool
