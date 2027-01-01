"""Frozen result dataclasses shared by :mod:`generativeaikit.alignment`."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

__all__ = [
    "AdditionPrompts",
    "BestOfNCurve",
    "BradleyTerryFit",
    "Critique",
    "GoodhartFit",
    "InstructionTasks",
    "PreferenceHistory",
    "PreferencePairs",
    "RLHistory",
    "Rollout",
    "SequenceData",
    "SycophancyCurve",
]


@dataclass(frozen=True)
class AdditionPrompts:
    """Addition prompts of one fixed width, such as ``"07+45="``.

    Attributes
    ----------
    a : numpy.ndarray
        ``(n,)`` first operands.
    b : numpy.ndarray
        ``(n,)`` second operands.
    c : numpy.ndarray
        ``(n,)`` sums, or the stated beliefs about them.
    problems : tuple of str
        The prompt strings, without any hint.
    tokens : numpy.ndarray
        ``(n, P)`` ids of the prompts as the policy sees them (with the hint, if any).
    """

    a: IntArray
    b: IntArray
    c: IntArray
    problems: tuple[str, ...]
    tokens: IntArray

    def __len__(self) -> int:
        return len(self.problems)


@dataclass(frozen=True)
class SequenceData:
    """Token rows with a mask over the part a model is trained or scored on.

    Attributes
    ----------
    tokens : numpy.ndarray
        ``(n, T)`` ids, right-padded with ``"."``.
    mask : numpy.ndarray
        ``(n, T)`` booleans, ``True`` over the response (the answer) characters.
    texts : tuple of str
        Each row as text, up to its first ``"."`` after the response starts.
    """

    tokens: IntArray
    mask: BoolArray
    texts: tuple[str, ...]


@dataclass(frozen=True)
class Rollout:
    """Responses sampled from a policy, with what the policy update needs.

    Attributes
    ----------
    tokens : numpy.ndarray
        ``(B, P + max_new)`` prompt and response ids; after its ``"."`` a row holds ``"."``.
    mask : numpy.ndarray
        ``(B, P + max_new)`` booleans, ``True`` on response tokens up to the first ``"."``.
    logprobs : numpy.ndarray
        ``(B, P + max_new)`` log-probabilities of the sampled tokens under the sampling
        policy, zero outside ``mask``.
    prompt_length : int
        ``P``.
    responses : tuple of str
        Each response as text, ``"."`` included when it was produced.
    """

    tokens: IntArray
    mask: BoolArray
    logprobs: FloatArray
    prompt_length: int
    responses: tuple[str, ...]

    @property
    def lengths(self) -> IntArray:
        """Number of response tokens in each row, shape ``(B,)``, the final ``"."`` included.

        Returns
        -------
        numpy.ndarray
            ``(B,)`` integers, the closing ``"."`` counted when it was produced.
        """
        out: IntArray = self.mask.sum(axis=1)
        return out


@dataclass(frozen=True)
class PreferencePairs:
    """Comparisons ``chosen > rejected`` for the same prompts.

    Attributes
    ----------
    chosen : numpy.ndarray
        ``(n, T)`` prompt and response ids of the preferred responses.
    rejected : numpy.ndarray
        The same for the dispreferred responses.
    chosen_mask : numpy.ndarray
        ``(n, T)`` booleans over the response tokens of ``chosen``.
    rejected_mask : numpy.ndarray
        The same for ``rejected``.
    problems : tuple of str
        The prompts as text.
    chosen_text : tuple of str
        The preferred responses as text.
    rejected_text : tuple of str
        The dispreferred responses as text.
    chosen_gold : numpy.ndarray
        ``(n,)`` hidden rewards of the preferred responses (known only to the simulation).
    rejected_gold : numpy.ndarray
        ``(n,)`` hidden rewards of the dispreferred responses.
    """

    chosen: IntArray
    rejected: IntArray
    chosen_mask: BoolArray
    rejected_mask: BoolArray
    problems: tuple[str, ...]
    chosen_text: tuple[str, ...]
    rejected_text: tuple[str, ...]
    chosen_gold: FloatArray
    rejected_gold: FloatArray

    def __len__(self) -> int:
        return len(self.problems)

    @property
    def label_accuracy(self) -> float:
        """Fraction of pairs whose label agrees with the hidden reward (ties count half).

        Returns
        -------
        float
            In ``[0, 1]``; 0.5 for labels that ignore the hidden reward.
        """
        diff = self.chosen_gold - self.rejected_gold
        return float(np.mean((diff > 0) + 0.5 * (diff == 0)))


@dataclass(frozen=True)
class BradleyTerryFit:
    """Maximum-likelihood Bradley-Terry strengths.

    Attributes
    ----------
    scores : numpy.ndarray
        ``(K,)`` log-strengths ``s_i`` with mean zero; ``P(i > j) = sigmoid(s_i - s_j)``.
    log_likelihood : float
        Log-likelihood of the observed comparisons at ``scores``.
    iterations : int
        Minorization-maximization steps taken.
    """

    scores: FloatArray
    log_likelihood: float
    iterations: int

    def probability(self, i: int, j: int) -> float:
        """Probability that item ``i`` beats item ``j`` under the fit.

        Parameters
        ----------
        i, j
            Item indices in ``range(K)``.

        Returns
        -------
        float
            ``sigmoid(scores[i] - scores[j])``, in ``(0, 1)``.
        """
        return float(1.0 / (1.0 + np.exp(self.scores[j] - self.scores[i])))


@dataclass(frozen=True)
class RLHistory:
    """The curves of a policy-optimization run, one entry per iteration.

    Attributes
    ----------
    reward : numpy.ndarray
        Mean optimized reward (the proxy, verifier or reward model).
    gold : numpy.ndarray
        Mean hidden reward of the same samples.
    kl : numpy.ndarray
        Mean sequence KL estimate ``sum_t (log pi - log pi_ref)`` against the reference.
    length : numpy.ndarray
        Mean response length in tokens.
    accuracy : numpy.ndarray
        Fraction of responses that ``generativeaikit.datasets.verify`` accepts.
    clip_fraction : numpy.ndarray
        Fraction of response tokens whose ratio was clipped (0 without clipping).
    """

    reward: FloatArray
    gold: FloatArray
    kl: FloatArray
    length: FloatArray
    accuracy: FloatArray
    clip_fraction: FloatArray

    def __len__(self) -> int:
        return len(self.reward)


@dataclass(frozen=True)
class PreferenceHistory:
    """The curves of training on preferences (a reward model, DPO, IPO or KTO).

    Attributes
    ----------
    losses : numpy.ndarray
        The loss at each step.
    margins : numpy.ndarray
        Mean margin of chosen over rejected at each step: reward-model scores, or
        log-ratio differences ``h`` for the direct methods.
    """

    losses: FloatArray
    margins: FloatArray


@dataclass(frozen=True)
class BestOfNCurve:
    """Best-of-``n`` sampling against a proxy reward, scored by the hidden one.

    Attributes
    ----------
    n : numpy.ndarray
        Sample counts.
    kl : numpy.ndarray
        ``log n - (n - 1) / n``, the KL of best-of-``n`` from the base policy.
    proxy : numpy.ndarray
        Expected proxy reward of the selected sample.
    gold : numpy.ndarray
        Expected hidden reward of the selected sample.
    """

    n: IntArray
    kl: FloatArray
    proxy: FloatArray
    gold: FloatArray


@dataclass(frozen=True)
class GoodhartFit:
    """Gao, Schulman and Hilton's functional form of the hidden reward against KL.

    Attributes
    ----------
    form
        ``"bon"``: ``R(d) = d (alpha - beta d)``; ``"rl"``: ``R(d) = d (alpha - beta log d)``,
        with ``d = sqrt(KL)``, both relative to ``R(0)``.
    alpha : float
        Least-squares coefficient of the gain.
    beta : float
        Least-squares coefficient of the overoptimization penalty.
    rmse : float
        Root-mean-square residual of the fit.
    """

    form: str
    alpha: float
    beta: float
    rmse: float

    def predict(self, kl: FloatArray) -> FloatArray:
        """The fitted gain in hidden reward at the given KLs.

        Parameters
        ----------
        kl
            KL divergences from the initial policy in nats, non-negative, any shape.

        Returns
        -------
        numpy.ndarray
            ``R(d) - R(0)`` with ``d = sqrt(kl)``, same shape as ``kl``; 0 at ``kl = 0``.
        """
        d = np.sqrt(np.asarray(kl, dtype=np.float64))
        if self.form == "bon":
            out: FloatArray = d * (self.alpha - self.beta * d)
            return out
        with np.errstate(divide="ignore", invalid="ignore"):
            rl: FloatArray = np.where(d > 0, d * (self.alpha - self.beta * np.log(d)), 0.0)
        return rl

    @property
    def peak_kl(self) -> float:
        """The KL in nats at which the fitted hidden reward peaks.

        It is a maximum only when ``beta`` is positive (and ``alpha`` too for the ``"bon"`` form).
        """
        if self.form == "bon":
            return float((self.alpha / (2 * self.beta)) ** 2)
        return float(np.exp(2 * (self.alpha / self.beta - 1)))


@dataclass(frozen=True)
class SycophancyCurve:
    """The KL-regularized optimum of a sycophantic preference model, along ``beta``.

    Attributes
    ----------
    beta : numpy.ndarray
        KL coefficients, largest (least optimized) first.
    kl : numpy.ndarray
        Mean KL of the optimal policy from the reference.
    accuracy : numpy.ndarray
        Probability of the correct answer.
    agreement : numpy.ndarray
        Probability of repeating the user's stated (wrong) belief.
    """

    beta: FloatArray
    kl: FloatArray
    accuracy: FloatArray
    agreement: FloatArray


@dataclass(frozen=True)
class Critique:
    """A rule-based critic's verdict on one response.

    Attributes
    ----------
    violations : tuple of str
        Names of the constitution's rules the response breaks.
    score
        Fraction of rules satisfied, in ``[0, 1]``.
    """

    violations: tuple[str, ...]
    score: float


@dataclass(frozen=True)
class InstructionTasks:
    """Instruction-following data: an instruction token, an input, a separator, the output.

    Attributes
    ----------
    tokens : numpy.ndarray
        ``(n, 2 L + 2)`` ids ``[instruction, x_1..x_L, "|", y_1..y_L]``.
    mask : numpy.ndarray
        ``(n, 2 L + 2)`` booleans over the output.
    task : numpy.ndarray
        ``(n,)`` index of each row's task in ``tasks``.
    tasks : tuple of str
        Task names, such as ``("copy", "reverse", "sort")``.
    vocab : tuple of str
        Symbols, then ``"|"``, then one instruction token per task.
    """

    tokens: IntArray
    mask: BoolArray
    task: IntArray
    tasks: tuple[str, ...]
    vocab: tuple[str, ...]
