"""Frozen result dataclasses shared by :mod:`generativeaikit.decoding`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

__all__ = [
    "BeamSearchResult",
    "ChiSquareTest",
    "FSM",
    "Generation",
    "HMM",
    "HMMSample",
    "ParallelDecodeResult",
    "SpeculativeResult",
    "TokenIndex",
    "ViterbiPath",
    "WatermarkDetection",
]

if TYPE_CHECKING:
    IntArray = npt.NDArray[np.int64]
    FloatArray = npt.NDArray[np.float64]
    BoolArray = npt.NDArray[np.bool_]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    IntArray = FloatArray = BoolArray = np.ndarray


@dataclass(frozen=True)
class Generation:
    """Tokens produced by a decoder after a prompt.

    Attributes
    ----------
    tokens
        The generated ids, without the prompt.
    log_probs
        The model's (unprocessed) log probability of each generated token.
    """

    tokens: IntArray
    log_probs: FloatArray

    @property
    def log_prob(self) -> float:
        """Total log probability of the continuation under the model."""
        return float(self.log_probs.sum())


@dataclass(frozen=True)
class ChiSquareTest:
    """Pearson's goodness-of-fit test of sample counts against probabilities.

    Attributes
    ----------
    statistic
        :math:`\\sum_i (O_i - E_i)^2 / E_i` over the categories with :math:`E_i > 0`.
    dof
        Degrees of freedom: the number of such categories minus one.
    p_value
        Upper tail of the chi-square distribution at ``statistic``.
    observed, expected
        The counts and their expectations.
    """

    statistic: float
    dof: int
    p_value: float
    observed: FloatArray
    expected: FloatArray


@dataclass(frozen=True)
class HMM:
    """A discrete hidden Markov model.

    Attributes
    ----------
    start
        Initial state probabilities ``(S,)``.
    transition
        ``transition[i, j]`` is :math:`P(s_{t+1} = j \\mid s_t = i)`, shape ``(S, S)``.
    emission
        ``emission[i, o]`` is :math:`P(o_t = o \\mid s_t = i)`, shape ``(S, O)``.
    """

    start: FloatArray
    transition: FloatArray
    emission: FloatArray

    @property
    def n_states(self) -> int:
        """Number of hidden states."""
        return int(self.start.shape[0])


@dataclass(frozen=True)
class HMMSample:
    """Hidden states and observations drawn from an :class:`HMM`."""

    states: IntArray
    observations: IntArray


@dataclass(frozen=True)
class ViterbiPath:
    """The most probable state sequence and its joint log probability with the data."""

    states: IntArray
    log_prob: float


@dataclass(frozen=True)
class BeamSearchResult:
    """Finished hypotheses of a beam search, best first.

    Attributes
    ----------
    sequences : tuple of ndarray
        One id array per hypothesis (without the prompt, with the end token if reached).
    log_probs
        Total log probability of each hypothesis.
    scores
        The ranking score: ``log_probs`` divided by the length penalty.
    groups
        The diverse-beam-search group of each hypothesis (all zeros for plain beam search).
    """

    sequences: tuple[IntArray, ...]
    log_probs: FloatArray
    scores: FloatArray
    groups: IntArray

    @property
    def best(self) -> IntArray:
        """The highest-scoring sequence."""
        return self.sequences[0]

    @property
    def lengths(self) -> IntArray:
        """Length of each hypothesis."""
        return np.array([len(s) for s in self.sequences], dtype=np.int64)


@dataclass(frozen=True)
class SpeculativeResult:
    """Output of speculative sampling.

    Attributes
    ----------
    tokens
        Generated ids, without the prompt.
    accepted
        Draft tokens accepted in each round, ``0`` to ``gamma``.
    gamma
        Draft tokens proposed per round.
    """

    tokens: IntArray
    accepted: IntArray
    gamma: int

    @property
    def acceptance_rate(self) -> float:
        """Fraction of draft tokens the target accepted."""
        return float(self.accepted.sum() / (self.gamma * len(self.accepted)))

    @property
    def tokens_per_round(self) -> float:
        """Mean tokens emitted per target-model call (accepted drafts plus one)."""
        return float(len(self.tokens) / len(self.accepted))


@dataclass(frozen=True)
class ParallelDecodeResult:
    """Output of a draft-and-verify greedy decoder (blockwise parallel or Medusa).

    Attributes
    ----------
    tokens
        Generated ids, without the prompt; equal to greedy decoding.
    accepted
        Tokens emitted by each verification call (at least one).
    """

    tokens: IntArray
    accepted: IntArray

    @property
    def n_calls(self) -> int:
        """Number of verification calls to the base model."""
        return len(self.accepted)

    @property
    def mean_accepted(self) -> float:
        """Mean tokens per call; greedy decoding has 1."""
        return float(self.accepted.mean())


@dataclass(frozen=True)
class WatermarkDetection:
    """A green-list watermark test.

    Attributes
    ----------
    z_score
        :math:`(|s|_G - \\gamma T) / \\sqrt{T \\gamma (1 - \\gamma)}`.
    green
        Number of scored tokens on their green list.
    scored
        Number of scored tokens :math:`T`.
    threshold
        The z-score above which the text is called watermarked.
    """

    z_score: float
    green: int
    scored: int
    threshold: float

    @property
    def detected(self) -> bool:
        """Whether ``z_score`` exceeds ``threshold``."""
        return self.z_score > self.threshold


@dataclass(frozen=True)
class FSM:
    """A deterministic finite-state machine over a character alphabet.

    Attributes
    ----------
    transitions
        ``transitions[state, i]`` is the next state on ``alphabet[i]``, or ``-1``.
        State ``0`` is the start; every live state can reach an accepting one.
    accepting
        Which states accept.
    alphabet
        The characters, one per column.
    """

    transitions: IntArray
    accepting: BoolArray
    alphabet: str

    @property
    def n_states(self) -> int:
        """Number of states."""
        return int(self.transitions.shape[0])

    def walk(self, text: str, state: int = 0) -> int:
        """The state after reading ``text`` from ``state``, or ``-1`` if it is rejected."""
        for ch in text:
            i = self.alphabet.find(ch)
            if state < 0 or i < 0:
                return -1
            state = int(self.transitions[state, i])
        return state

    def accepts(self, text: str) -> bool:
        """Whether ``text`` is in the language."""
        state = self.walk(text)
        return state >= 0 and bool(self.accepting[state])


@dataclass(frozen=True)
class TokenIndex:
    """The FSM state reached by each token from each state (Willard and Louf's index).

    Attributes
    ----------
    next_state
        ``next_state[state, token]`` or ``-1`` where the token is not allowed; tokens that
        would strand the decoder in a state with no way to finish are removed.
    accepting
        Which FSM states accept.
    """

    next_state: IntArray
    accepting: BoolArray

    def allowed(self, state: int) -> BoolArray:
        """Mask of the tokens allowed in ``state``."""
        return np.asarray(self.next_state[state] >= 0)

    def walk(self, tokens: IntArray, state: int = 0) -> int:
        """The state after ``tokens``, or ``-1`` if one is not allowed."""
        for t in tokens:
            if state < 0:
                return -1
            state = int(self.next_state[state, int(t)])
        return state
