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
    "HMMPosterior",
    "HMMSample",
    "MBRResult",
    "ParallelDecodeResult",
    "SpeculativeResult",
    "TokenIndex",
    "ViterbiPath",
    "WatermarkDetection",
    "WatermarkPValue",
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
        The generated ids ``(n,)``, without the prompt.
    log_probs
        The model's (unprocessed) log probability of each generated token,
        shape ``(n,)``.
    """

    tokens: IntArray
    log_probs: FloatArray

    @property
    def log_prob(self) -> float:
        """Total log probability of the continuation under the model, in nats.

        The sum of ``log_probs``, so it is measured before any temperature, truncation or penalty.
        """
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
    observed
        Count of each category, shape ``(K,)``.
    expected
        Expected count :math:`E_i` of each category, shape ``(K,)``.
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
        """Number of hidden states ``S``.

        It is the length of ``start`` and of each side of ``transition``.
        """
        return int(self.start.shape[0])


@dataclass(frozen=True)
class HMMSample:
    """Hidden states and observations drawn from an :class:`HMM`.

    Attributes
    ----------
    states
        The hidden state at each step ``(T,)``.
    observations
        The symbol emitted at each step ``(T,)``.
    """

    states: IntArray
    observations: IntArray


@dataclass(frozen=True)
class ViterbiPath:
    """The most probable state sequence given the observations.

    Attributes
    ----------
    states
        One state per observation ``(T,)``.
    log_prob
        Joint log probability of these states and the observations, in nats.
    """

    states: IntArray
    log_prob: float


@dataclass(frozen=True)
class HMMPosterior:
    """State probabilities of an :class:`HMM` given the whole observation sequence.

    Attributes
    ----------
    probs
        ``probs[t, i]`` is :math:`P(s_t = i \\mid o_{1:T})`, shape ``(T, S)``.
    log_likelihood
        :math:`\\log P(o_{1:T})`, summed over all state paths, in nats.
    """

    probs: FloatArray
    log_likelihood: float

    @property
    def states(self) -> IntArray:
        """The most probable state at each step ``(T,)``, known as posterior decoding.

        Ties go to the lower state. The sequence maximises the expected number of correct states,
        and may use a transition of probability zero.
        """
        out: IntArray = np.argmax(self.probs, axis=1)
        return out


@dataclass(frozen=True)
class MBRResult:
    """The choice of a minimum Bayes risk decoder.

    Attributes
    ----------
    best
        The candidate with the highest expected utility, a 1-D id array.
    index
        Its position among the candidates.
    expected_utility
        Expected utility of every candidate ``(N,)``, in the units of the utility.
    """

    best: IntArray
    index: int
    expected_utility: FloatArray


@dataclass(frozen=True)
class BeamSearchResult:
    """Finished hypotheses of a beam search, best first.

    Attributes
    ----------
    sequences : tuple of ndarray
        One id array per hypothesis (without the prompt, with the end token if reached).
    log_probs
        Total log probability of each hypothesis, in nats.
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
        """The highest-scoring sequence.

        This is the first entry of ``sequences``, a 1-D id array without the prompt.
        """
        return self.sequences[0]

    @property
    def lengths(self) -> IntArray:
        """Number of tokens in each hypothesis.

        The order is that of ``sequences``, and the end token counts if it was reached.
        """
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
        """Fraction of the proposed draft tokens that the target accepted, from ``0`` to ``1``.

        The denominator is ``gamma`` times the number of rounds.
        """
        return float(self.accepted.sum() / (self.gamma * len(self.accepted)))

    @property
    def tokens_per_round(self) -> float:
        """Mean number of tokens emitted per target-model call.

        Each round emits its accepted draft tokens plus one drawn from the target, so this lies
        between ``1`` and ``gamma + 1``, apart from a last round cut short by the requested length.
        """
        return float(len(self.tokens) / len(self.accepted))


@dataclass(frozen=True)
class ParallelDecodeResult:
    """Output of a draft-and-verify greedy decoder (blockwise, Medusa, lookahead or EAGLE).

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
        """Number of verification calls to the base model.

        Plain greedy decoding would need one per token.
        """
        return len(self.accepted)

    @property
    def mean_accepted(self) -> float:
        """Mean number of tokens emitted per verification call.

        This is the speed-up in model calls over plain greedy decoding, which emits exactly one.
        """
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
        """Whether the text is called watermarked.

        True when ``z_score`` is strictly above ``threshold``; a score equal to it does not count.
        """
        return self.z_score > self.threshold


@dataclass(frozen=True)
class WatermarkPValue:
    """The test of a distortion-free watermark.

    Attributes
    ----------
    score
        The test statistic; larger means stronger evidence of the watermark.
    p_value
        Probability that text written without the key scores at least as high.
    scored
        Number of scored tokens :math:`T`.
    """

    score: float
    p_value: float
    scored: int


@dataclass(frozen=True)
class FSM:
    """A deterministic finite-state machine over a character alphabet.

    Attributes
    ----------
    transitions
        ``transitions[state, i]`` is the next state on ``alphabet[i]``, or ``-1``.
        State ``0`` is the start; every live state can reach an accepting one.
    accepting
        Booleans ``(S,)``, true for the states that accept.
    alphabet
        The characters, one per column.
    """

    transitions: IntArray
    accepting: BoolArray
    alphabet: str

    @property
    def n_states(self) -> int:
        """Number of states.

        The start state ``0`` is included; the rejecting ``-1`` in ``transitions`` is not a state.
        """
        return int(self.transitions.shape[0])

    def walk(self, text: str, state: int = 0) -> int:
        """Read ``text`` one character at a time and return the state it ends in.

        Parameters
        ----------
        text : str
            Characters to read. One outside ``alphabet`` is rejected.
        state : int
            State to start from; the default ``0`` is the start state.

        Returns
        -------
        int
            The state reached, or ``-1`` if the text is rejected on the way.
        """
        for ch in text:
            i = self.alphabet.find(ch)
            if state < 0 or i < 0:
                return -1
            state = int(self.transitions[state, i])
        return state

    def accepts(self, text: str) -> bool:
        """Whether ``text`` is in the language.

        It is if reading it from the start state ends in an accepting state.

        Parameters
        ----------
        text : str
            The complete string to test.

        Returns
        -------
        bool
            ``True`` if the machine accepts the whole string, not only a prefix of it.
        """
        state = self.walk(text)
        return state >= 0 and bool(self.accepting[state])


@dataclass(frozen=True)
class TokenIndex:
    """The FSM state reached by each token from each state (Willard and Louf's index).

    Attributes
    ----------
    next_state
        Shape ``(S, V)``: ``next_state[state, token]``, or ``-1`` where the token is not
        allowed; tokens that would strand the decoder in a state with no way to finish are
        removed.
    accepting
        Booleans ``(S,)``, true for the FSM states that accept.
    """

    next_state: IntArray
    accepting: BoolArray

    def allowed(self, state: int) -> BoolArray:
        """Mask of the tokens that may be emitted in ``state``.

        Parameters
        ----------
        state : int
            An FSM state, ``0`` to ``S - 1``.

        Returns
        -------
        numpy.ndarray
            ``(V,)`` booleans, true for each token with a next state.
        """
        return np.asarray(self.next_state[state] >= 0)

    def walk(self, tokens: IntArray, state: int = 0) -> int:
        """Follow a token sequence through the index and return the state it ends in.

        Parameters
        ----------
        tokens : numpy.ndarray
            1-D array of token ids.
        state : int
            State to start from; the default ``0`` is the start state.

        Returns
        -------
        int
            The state reached, or ``-1`` if one of the tokens is not allowed.
        """
        for t in tokens:
            if state < 0:
                return -1
            state = int(self.next_state[state, int(t)])
        return state
