"""Frozen result dataclasses shared by :mod:`generativeaikit.scaling`.

The fits carry their own closed forms: :class:`PowerLawFit` and :class:`ChinchillaFit`
predict losses, and :class:`ChinchillaFit` also gives the compute-optimal allocation, so
the examples fit once and then read every curve off the result.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from generativeaikit.neural import TinyGPT

__all__ = [
    "AnswerScores",
    "ChinchillaBootstrap",
    "ChinchillaFit",
    "Corpus",
    "CortesFit",
    "DoubleDescentCurve",
    "GrokkingRun",
    "InferenceOptimal",
    "IsoFlopFit",
    "KaplanFit",
    "LMRun",
    "LearningCurve",
    "ManifoldScaling",
    "PowerLawFit",
    "RepetitionFit",
    "Sweep",
    "TransferFit",
]

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class PowerLawFit:
    """``L(x) = E + A x^(-alpha)``: a power law with an irreducible loss ``E``.

    Attributes
    ----------
    E
        The irreducible loss, the limit as ``x`` grows (0 for a pure power law).
    A
        The scale of the reducible part.
    alpha
        The exponent.
    rmse
        Root-mean-square error of the fit in ``log L``.

    Examples
    --------
    >>> fit = PowerLawFit(1.0, 2.0, 0.5, 0.0)
    >>> float(fit.predict(4.0)), float(fit.reducible(4.0))
    (2.0, 1.0)
    """

    E: float
    A: float
    alpha: float
    rmse: float

    def predict(self, x: npt.ArrayLike) -> FloatArray:
        """Return ``E + A x^(-alpha)``."""
        return self.E + self.reducible(x)

    def reducible(self, x: npt.ArrayLike) -> FloatArray:
        """Return the reducible part ``A x^(-alpha)``."""
        return np.asarray(self.A * np.asarray(x, dtype=np.float64) ** -self.alpha)

    def inverse(self, loss: npt.ArrayLike) -> FloatArray:
        """Return the ``x`` at which the fit reaches ``loss`` (``inf`` at or below ``E``)."""
        gap = np.asarray(loss, dtype=np.float64) - self.E
        with np.errstate(divide="ignore", invalid="ignore"):
            x = (self.A / gap) ** (1.0 / self.alpha)
        return np.asarray(np.where(gap > 0, x, np.inf))


@dataclass(frozen=True)
class KaplanFit:
    """Kaplan et al.'s ``L(N, D) = [(N_c / N)^(alpha_N / alpha_D) + D_c / D]^alpha_D``.

    Attributes
    ----------
    N_c, D_c
        The parameter and data scales.
    alpha_N, alpha_D
        The exponents of ``L(N)`` (``D`` infinite) and ``L(D)`` (``N`` infinite).
    rmse
        Root-mean-square error of the fit in ``log L``.

    Examples
    --------
    >>> fit = KaplanFit(1.0, 1.0, 0.5, 0.5, 0.0)
    >>> float(fit.predict(1.0, 1.0)) == 2.0**0.5
    True
    """

    N_c: float
    D_c: float
    alpha_N: float
    alpha_D: float
    rmse: float

    def predict(self, N: npt.ArrayLike, D: npt.ArrayLike) -> FloatArray:
        """Return ``L(N, D)``."""
        N = np.asarray(N, dtype=np.float64)
        D = np.asarray(D, dtype=np.float64)
        ratio = self.alpha_N / self.alpha_D
        return np.asarray(((self.N_c / N) ** ratio + self.D_c / D) ** self.alpha_D)

    def loss_vs_params(self, N: npt.ArrayLike) -> FloatArray:
        """Return ``L(N) = (N_c / N)^alpha_N``, the limit of infinite data."""
        return np.asarray((self.N_c / np.asarray(N, dtype=np.float64)) ** self.alpha_N)

    def loss_vs_data(self, D: npt.ArrayLike) -> FloatArray:
        """Return ``L(D) = (D_c / D)^alpha_D``, the limit of infinite parameters."""
        return np.asarray((self.D_c / np.asarray(D, dtype=np.float64)) ** self.alpha_D)


@dataclass(frozen=True)
class ChinchillaFit:
    """Hoffmann et al.'s parametric loss ``L(N, D) = E + A / N^alpha + B / D^beta``.

    Attributes
    ----------
    E, A, B
        The irreducible loss and the scales of the parameter and data terms.
    alpha, beta
        The parameter and data exponents.
    loss
        The final Huber objective of the fit, on ``log L``.

    Examples
    --------
    >>> fit = ChinchillaFit(1.0, 1.0, 1.0, 0.5, 0.5, 0.0)
    >>> float(fit.predict(4.0, 4.0))
    2.0
    >>> fit.a, fit.b
    (0.5, 0.5)
    """

    E: float
    A: float
    B: float
    alpha: float
    beta: float
    loss: float

    @property
    def a(self) -> float:
        """``beta / (alpha + beta)``: the exponent of ``N_opt ∝ C^a``."""
        return self.beta / (self.alpha + self.beta)

    @property
    def b(self) -> float:
        """``alpha / (alpha + beta)``: the exponent of ``D_opt ∝ C^b``."""
        return self.alpha / (self.alpha + self.beta)

    @property
    def params(self) -> FloatArray:
        """``(E, A, B, alpha, beta)`` as an array."""
        return np.array([self.E, self.A, self.B, self.alpha, self.beta])

    def predict(self, N: npt.ArrayLike, D: npt.ArrayLike) -> FloatArray:
        """Return ``E + A N^(-alpha) + B D^(-beta)``."""
        N = np.asarray(N, dtype=np.float64)
        D = np.asarray(D, dtype=np.float64)
        return np.asarray(self.E + self.A * N**-self.alpha + self.B * D**-self.beta)

    def optimal(self, C: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Return ``(N_opt, D_opt)`` minimizing the loss under ``C = 6 N D``.

        ``N_opt = G (C / 6)^a`` and ``D_opt = (C / 6)^b / G`` with
        ``G = (alpha A / (beta B))^(1 / (alpha + beta))`` (Hoffmann et al. 2022, eq. 4).
        """
        C6 = np.asarray(C, dtype=np.float64) / 6.0
        G = (self.alpha * self.A / (self.beta * self.B)) ** (1.0 / (self.alpha + self.beta))
        return np.asarray(G * C6**self.a), np.asarray(C6**self.b / G)


@dataclass(frozen=True)
class ChinchillaBootstrap:
    """Bootstrap resamples of a :class:`ChinchillaFit`.

    Attributes
    ----------
    fit
        The fit on all the runs.
    samples : numpy.ndarray
        ``(n_boot, 5)`` refitted ``(E, A, B, alpha, beta)``, one row per resample.
    """

    fit: ChinchillaFit
    samples: FloatArray

    NAMES = ("E", "A", "B", "alpha", "beta")

    def values(self, name: str) -> FloatArray:
        """Return the resampled values of ``name``: a parameter, ``"a"`` or ``"b"``."""
        s = self.samples
        if name == "a":
            return np.asarray(s[:, 4] / (s[:, 3] + s[:, 4]))
        if name == "b":
            return np.asarray(s[:, 3] / (s[:, 3] + s[:, 4]))
        if name not in self.NAMES:
            raise ValueError(f"unknown parameter {name!r}")
        return np.asarray(s[:, self.NAMES.index(name)])

    def interval(self, name: str, level: float = 0.8) -> tuple[float, float]:
        """Return the central ``level`` percentile interval of ``name``."""
        if not 0.0 < level < 1.0:
            raise ValueError("level must lie in (0, 1)")
        lo, hi = np.quantile(self.values(name), [(1 - level) / 2, (1 + level) / 2])
        return float(lo), float(hi)


@dataclass(frozen=True)
class IsoFlopFit:
    """Chinchilla's approach 2: the minimum of a parabola in ``log N`` per budget.

    Attributes
    ----------
    budgets : numpy.ndarray
        ``(K,)`` compute budgets ``C``.
    N_opt, loss_opt : numpy.ndarray
        ``(K,)`` loss-minimizing model sizes and their losses.
    a
        Exponent of ``N_opt ∝ C^a``, from a log-log line through ``N_opt``.
    coefficients : numpy.ndarray
        ``(K, 3)`` parabola coefficients in ``log N``, highest power first.
    """

    budgets: FloatArray
    N_opt: FloatArray
    loss_opt: FloatArray
    a: float
    coefficients: FloatArray


@dataclass(frozen=True)
class Sweep:
    """A table of training runs: the final validation loss of each ``(N, D)``.

    Attributes
    ----------
    params : numpy.ndarray
        ``(R,)`` non-embedding parameter counts ``N``.
    tokens : numpy.ndarray
        ``(R,)`` training tokens ``D``.
    loss : numpy.ndarray
        ``(R,)`` final validation losses, in nats per token.
    budget : numpy.ndarray
        ``(R,)`` the compute budget each run was planned for (``6 N D`` rounded to whole
        steps), so isoFLOP slices can be grouped exactly.
    head_params : numpy.ndarray
        ``(R,)`` parameters of the tied output projection, ``d_model * vocab``: the
        last-layer compute that Kaplan et al. left out (Porian et al. 2024).
    """

    params: FloatArray
    tokens: FloatArray
    loss: FloatArray
    budget: FloatArray
    head_params: FloatArray

    @property
    def compute(self) -> FloatArray:
        """``6 N D`` with ``N`` the non-embedding parameters (Kaplan et al.)."""
        return np.asarray(6.0 * self.params * self.tokens)

    @property
    def compute_with_head(self) -> FloatArray:
        """``6 (N + d V) D``: the output projection's compute counted too."""
        return np.asarray(6.0 * (self.params + self.head_params) * self.tokens)

    def __len__(self) -> int:
        return int(self.params.shape[0])


@dataclass(frozen=True)
class Corpus:
    """A token stream with a train/validation split.

    Attributes
    ----------
    name
        ``"text"``, ``"image"``, ``"math"`` or ``"reversed"``.
    train, val : numpy.ndarray
        Token ids.
    vocab_size
        Size of the vocabulary.
    """

    name: str
    train: IntArray
    val: IntArray
    vocab_size: int


@dataclass(frozen=True)
class LearningCurve:
    """Training and test error against the number of training examples.

    Attributes
    ----------
    sizes : numpy.ndarray
        ``(K,)`` training-set sizes (or ``alpha = P / N`` for a perceptron).
    train_error, test_error : numpy.ndarray
        ``(K,)`` errors averaged over trials.
    theory : numpy.ndarray or None
        ``(K,)`` the closed-form test error where one exists, else ``None``.
    """

    sizes: FloatArray
    train_error: FloatArray
    test_error: FloatArray
    theory: FloatArray | None = None


@dataclass(frozen=True)
class CortesFit:
    """Cortes et al.'s joint fit: test ``a + b n^-alpha``, training ``a - c n^-beta``.

    Attributes
    ----------
    asymptote
        ``a``, the error both curves approach as ``n`` grows.
    b, alpha
        The test-error power law.
    c, beta
        The training-error power law.
    """

    asymptote: float
    b: float
    alpha: float
    c: float
    beta: float

    def test(self, n: npt.ArrayLike) -> FloatArray:
        """Return the fitted test error at ``n``."""
        return np.asarray(self.asymptote + self.b * np.asarray(n, dtype=np.float64) ** -self.alpha)

    def train(self, n: npt.ArrayLike) -> FloatArray:
        """Return the fitted training error at ``n``."""
        return np.asarray(self.asymptote - self.c * np.asarray(n, dtype=np.float64) ** -self.beta)


@dataclass(frozen=True)
class DoubleDescentCurve:
    """Train and test error of min-norm random-features regression against width.

    Attributes
    ----------
    features : numpy.ndarray
        ``(K,)`` numbers of random features ``p``.
    train_error, test_error : numpy.ndarray
        ``(K,)`` mean squared errors averaged over trials.
    n_train
        The number of training points: the interpolation threshold is ``p = n_train``.
    """

    features: IntArray
    train_error: FloatArray
    test_error: FloatArray
    n_train: int


@dataclass(frozen=True)
class ManifoldScaling:
    """Loss of a piecewise-linear model against its size on a ``d``-dimensional manifold.

    Attributes
    ----------
    params : numpy.ndarray
        ``(K,)`` parameter counts.
    loss : numpy.ndarray
        ``(K,)`` test mean squared errors.
    dimension
        The intrinsic dimension ``d`` of the data.
    fit
        A pure power law through ``(params, loss)``; Sharma and Kaplan predict
        ``fit.alpha ≈ 4 / d``.
    """

    params: FloatArray
    loss: FloatArray
    dimension: int
    fit: PowerLawFit


@dataclass(frozen=True)
class TransferFit:
    """Hernandez et al.'s ``D_T = k D_F^alpha N^beta``: data transferred by pretraining.

    Attributes
    ----------
    coefficient, alpha, beta
        The fitted constant ``k`` and the fine-tuning-data and parameter exponents.
    """

    coefficient: float
    alpha: float
    beta: float

    def predict(self, D_F: npt.ArrayLike, N: npt.ArrayLike) -> FloatArray:
        """Return ``k D_F^alpha N^beta``."""
        D_F = np.asarray(D_F, dtype=np.float64)
        N = np.asarray(N, dtype=np.float64)
        return np.asarray(self.coefficient * D_F**self.alpha * N**self.beta)


@dataclass(frozen=True)
class RepetitionFit:
    """Muennighoff et al.'s decaying value of repeated data.

    ``D' = U + U R* (1 - exp(-R / R*))`` with ``R = D / U - 1`` repetitions beyond the
    first epoch.

    Attributes
    ----------
    R_star
        The repetition scale: after about ``R*`` repeats, more epochs add little.
    rmse
        Root-mean-square error in ``log L`` of the fresh-data curve evaluated at ``D'``.
    """

    R_star: float
    rmse: float

    def effective_tokens(self, unique: npt.ArrayLike, tokens: npt.ArrayLike) -> FloatArray:
        """Return ``D'`` for ``unique`` tokens seen ``tokens / unique`` times in total."""
        U = np.asarray(unique, dtype=np.float64)
        R = np.maximum(np.asarray(tokens, dtype=np.float64) / U - 1.0, 0.0)
        return np.asarray(U + U * self.R_star * (1.0 - np.exp(-R / self.R_star)))


@dataclass(frozen=True)
class InferenceOptimal:
    """Sardana and Frankle's cheapest model for a loss target and an inference demand.

    Attributes
    ----------
    loss
        The target loss.
    inference_tokens
        Tokens the model will generate over its lifetime.
    N, D
        The parameter count and training tokens minimizing total FLOPs.
    train_flops, inference_flops
        ``6 N D`` and ``2 N D_inf``.
    """

    loss: float
    inference_tokens: float
    N: float
    D: float
    train_flops: float
    inference_flops: float

    @property
    def total_flops(self) -> float:
        """Training plus inference FLOPs."""
        return self.train_flops + self.inference_flops


@dataclass(frozen=True)
class GrokkingRun:
    """Accuracy and loss curves of one modular-addition run.

    Attributes
    ----------
    steps : numpy.ndarray
        ``(K,)`` the evaluated steps.
    train_acc, val_acc : numpy.ndarray
        ``(K,)`` accuracies on the training and held-out pairs.
    train_loss, val_loss : numpy.ndarray
        ``(K,)`` cross-entropy losses.
    weight_norm : numpy.ndarray
        ``(K,)`` the global L2 norm of the parameters.
    """

    steps: IntArray
    train_acc: FloatArray
    val_acc: FloatArray
    train_loss: FloatArray
    val_loss: FloatArray
    weight_norm: FloatArray

    def first_step(self, which: str, threshold: float = 0.99) -> int:
        """Return the first evaluated step where ``which`` accuracy reaches ``threshold``.

        Returns ``-1`` if it never does.
        """
        acc = {"train": self.train_acc, "val": self.val_acc}[which]
        hits = np.flatnonzero(acc >= threshold)
        return int(self.steps[hits[0]]) if hits.size else -1


@dataclass(frozen=True)
class AnswerScores:
    """Teacher-forced scores of a model on the answer tokens of arithmetic problems.

    Attributes
    ----------
    prob : numpy.ndarray
        ``(n, L)`` probability of the correct token at each answer position.
    correct : numpy.ndarray
        ``(n, L)`` whether the argmax is the correct token.
    mask : numpy.ndarray
        ``(n, L)`` which positions belong to the answer.
    """

    prob: FloatArray
    correct: BoolArray
    mask: BoolArray


@dataclass(frozen=True)
class LMRun:
    """One trained :class:`~generativeaikit.neural.TinyGPT` and the numbers a sweep keeps of it.

    Attributes
    ----------
    model
        The trained model.
    train_loss : numpy.ndarray
        ``(steps,)`` the training loss at every step.
    val_loss
        Final loss on the fixed validation windows, in nats per token.
    params
        Non-embedding parameters ``N``.
    head_params
        Parameters of the tied output projection, ``d_model * vocab``.
    tokens
        Training tokens ``D = steps * batch * context``.
    """

    model: TinyGPT
    train_loss: FloatArray
    val_loss: float
    params: int
    head_params: int
    tokens: int
