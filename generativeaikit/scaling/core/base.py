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
    "BrokenPowerLaw",
    "ChinchillaBootstrap",
    "ChinchillaFit",
    "ConstructiveFit",
    "Corpus",
    "CortesFit",
    "DoubleDescentCurve",
    "EpochCurve",
    "GrokkingRun",
    "InferenceOptimal",
    "IsoFlopFit",
    "KaplanFit",
    "LMRun",
    "LargeBatchFit",
    "LearningCurve",
    "ManifoldScaling",
    "PowerLawFit",
    "PrecisionFit",
    "QuantaRun",
    "RepetitionFit",
    "RoutedFit",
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
        """Return ``E + A x^(-alpha)``.

        Parameters
        ----------
        x : array_like
            Resource values ``x > 0`` (tokens, parameters or examples), of any shape.

        Returns
        -------
        numpy.ndarray
            Fitted loss, the shape of ``x``.
        """
        return self.E + self.reducible(x)

    def reducible(self, x: npt.ArrayLike) -> FloatArray:
        """Return the reducible part ``A x^(-alpha)``.

        Parameters
        ----------
        x : array_like
            Resource values ``x > 0``, of any shape.

        Returns
        -------
        numpy.ndarray
            Loss above the floor ``E``, the shape of ``x``.
        """
        return np.asarray(self.A * np.asarray(x, dtype=np.float64) ** -self.alpha)

    def inverse(self, loss: npt.ArrayLike) -> FloatArray:
        """Return the ``x`` at which the fit reaches ``loss`` (``inf`` at or below ``E``).

        Parameters
        ----------
        loss : array_like
            Target losses, in the units of the fitted loss, of any shape.

        Returns
        -------
        numpy.ndarray
            Resource needed for each loss, the shape of ``loss``.
        """
        gap = np.asarray(loss, dtype=np.float64) - self.E
        with np.errstate(divide="ignore", invalid="ignore"):
            x = (self.A / gap) ** (1.0 / self.alpha)
        return np.asarray(np.where(gap > 0, x, np.inf))


@dataclass(frozen=True)
class KaplanFit:
    """Kaplan et al.'s ``L(N, D) = [(N_c / N)^(alpha_N / alpha_D) + D_c / D]^alpha_D``.

    Attributes
    ----------
    N_c
        The parameter scale.
    D_c
        The data scale, in tokens.
    alpha_N
        The exponent of ``L(N)``, at infinite ``D``.
    alpha_D
        The exponent of ``L(D)``, at infinite ``N``.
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
        """Return ``L(N, D)``.

        Parameters
        ----------
        N : array_like
            Non-embedding parameter counts.
        D : array_like
            Training tokens, broadcast against ``N``.

        Returns
        -------
        numpy.ndarray
            Fitted loss, of the broadcast shape of ``N`` and ``D``.
        """
        N = np.asarray(N, dtype=np.float64)
        D = np.asarray(D, dtype=np.float64)
        ratio = self.alpha_N / self.alpha_D
        return np.asarray(((self.N_c / N) ** ratio + self.D_c / D) ** self.alpha_D)

    def loss_vs_params(self, N: npt.ArrayLike) -> FloatArray:
        """Return ``L(N) = (N_c / N)^alpha_N``, the limit of infinite data.

        Parameters
        ----------
        N : array_like
            Non-embedding parameter counts, of any shape.

        Returns
        -------
        numpy.ndarray
            Fitted loss, the shape of ``N``.
        """
        return np.asarray((self.N_c / np.asarray(N, dtype=np.float64)) ** self.alpha_N)

    def loss_vs_data(self, D: npt.ArrayLike) -> FloatArray:
        """Return ``L(D) = (D_c / D)^alpha_D``, the limit of infinite parameters.

        Parameters
        ----------
        D : array_like
            Training tokens, of any shape.

        Returns
        -------
        numpy.ndarray
            Fitted loss, the shape of ``D``.
        """
        return np.asarray((self.D_c / np.asarray(D, dtype=np.float64)) ** self.alpha_D)


@dataclass(frozen=True)
class ChinchillaFit:
    """Hoffmann et al.'s parametric loss ``L(N, D) = E + A / N^alpha + B / D^beta``.

    Attributes
    ----------
    E
        The irreducible loss.
    A
        The scale of the parameter term.
    B
        The scale of the data term.
    alpha
        The parameter exponent.
    beta
        The data exponent.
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
        """Exponent of ``N_opt ∝ C^a``, equal to ``beta / (alpha + beta)``.

        Returns
        -------
        float
            In ``(0, 1)``; ``a + b = 1``, and ``a = 0.5`` scales model and data equally.
        """
        return self.beta / (self.alpha + self.beta)

    @property
    def b(self) -> float:
        """Exponent of ``D_opt ∝ C^b``, equal to ``alpha / (alpha + beta)``.

        Returns
        -------
        float
            In ``(0, 1)``, equal to ``1 - a``.
        """
        return self.alpha / (self.alpha + self.beta)

    @property
    def params(self) -> FloatArray:
        """``(E, A, B, alpha, beta)`` as an array.

        Returns
        -------
        numpy.ndarray
            ``(5,)`` fitted values, the columns of :class:`ChinchillaBootstrap` samples.
        """
        return np.array([self.E, self.A, self.B, self.alpha, self.beta])

    def predict(self, N: npt.ArrayLike, D: npt.ArrayLike) -> FloatArray:
        """Return ``E + A N^(-alpha) + B D^(-beta)``.

        Parameters
        ----------
        N : array_like
            Non-embedding parameter counts.
        D : array_like
            Training tokens, broadcast against ``N``.

        Returns
        -------
        numpy.ndarray
            Fitted loss, of the broadcast shape of ``N`` and ``D``.
        """
        N = np.asarray(N, dtype=np.float64)
        D = np.asarray(D, dtype=np.float64)
        return np.asarray(self.E + self.A * N**-self.alpha + self.B * D**-self.beta)

    def optimal(self, C: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Return ``(N_opt, D_opt)`` minimizing the loss under ``C = 6 N D``.

        ``N_opt = G (C / 6)^a`` and ``D_opt = (C / 6)^b / G`` with
        ``G = (alpha A / (beta B))^(1 / (alpha + beta))`` (Hoffmann et al. 2022, eq. 4).

        Parameters
        ----------
        C : array_like
            Training compute budgets in FLOPs, of any shape.

        Returns
        -------
        N_opt : numpy.ndarray
            Optimal parameter counts, the shape of ``C``.
        D_opt : numpy.ndarray
            Optimal training tokens, the shape of ``C``.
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
        """Return the resampled values of ``name``: a parameter, ``"a"`` or ``"b"``.

        Parameters
        ----------
        name : str
            ``"E"``, ``"A"``, ``"B"``, ``"alpha"``, ``"beta"``, or an allocation exponent
            ``"a"`` or ``"b"``.

        Returns
        -------
        numpy.ndarray
            ``(n_boot,)`` values, one per resampled fit.

        Raises
        ------
        ValueError
            If ``name`` is none of these.
        """
        s = self.samples
        if name == "a":
            return np.asarray(s[:, 4] / (s[:, 3] + s[:, 4]))
        if name == "b":
            return np.asarray(s[:, 3] / (s[:, 3] + s[:, 4]))
        if name not in self.NAMES:
            raise ValueError(f"unknown parameter {name!r}")
        return np.asarray(s[:, self.NAMES.index(name)])

    def interval(self, name: str, level: float = 0.8) -> tuple[float, float]:
        """Return the central ``level`` percentile interval of ``name``.

        Parameters
        ----------
        name : str
            Quantity, as in :meth:`values`.
        level : float
            Fraction of the resampled fits inside the interval, in ``(0, 1)``.

        Returns
        -------
        lo : float
            Lower end, the ``(1 - level) / 2`` quantile.
        hi : float
            Upper end, the ``(1 + level) / 2`` quantile.

        Raises
        ------
        ValueError
            If ``level`` is outside ``(0, 1)`` or ``name`` is unknown.
        """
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
    N_opt : numpy.ndarray
        ``(K,)`` loss-minimizing model sizes.
    loss_opt : numpy.ndarray
        ``(K,)`` losses at those sizes.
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
        """``6 N D`` with ``N`` the non-embedding parameters (Kaplan et al.).

        Returns
        -------
        numpy.ndarray
            ``(R,)`` training FLOPs, one per run.
        """
        return np.asarray(6.0 * self.params * self.tokens)

    @property
    def compute_with_head(self) -> FloatArray:
        """``6 (N + d V) D``, which counts the output projection's compute too.

        Returns
        -------
        numpy.ndarray
            ``(R,)`` training FLOPs, one per run.
        """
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
    train : numpy.ndarray
        Training token ids.
    val : numpy.ndarray
        Validation token ids.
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
    train_error : numpy.ndarray
        ``(K,)`` training errors averaged over trials.
    test_error : numpy.ndarray
        ``(K,)`` test errors averaged over trials.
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
    b
        The scale of the test-error power law.
    alpha
        The exponent of the test-error power law.
    c
        The scale of the training-error power law.
    beta
        The exponent of the training-error power law.
    """

    asymptote: float
    b: float
    alpha: float
    c: float
    beta: float

    def test(self, n: npt.ArrayLike) -> FloatArray:
        """Return the fitted test error at ``n``.

        Parameters
        ----------
        n : array_like
            Training-set sizes, of any shape.

        Returns
        -------
        numpy.ndarray
            ``asymptote + b n^(-alpha)``, the shape of ``n``.
        """
        return np.asarray(self.asymptote + self.b * np.asarray(n, dtype=np.float64) ** -self.alpha)

    def train(self, n: npt.ArrayLike) -> FloatArray:
        """Return the fitted training error at ``n``.

        Parameters
        ----------
        n : array_like
            Training-set sizes, of any shape.

        Returns
        -------
        numpy.ndarray
            ``asymptote - c n^(-beta)``, the shape of ``n``.
        """
        return np.asarray(self.asymptote - self.c * np.asarray(n, dtype=np.float64) ** -self.beta)


@dataclass(frozen=True)
class DoubleDescentCurve:
    """Train and test error of min-norm random-features regression against width.

    Attributes
    ----------
    features : numpy.ndarray
        ``(K,)`` numbers of random features ``p``.
    train_error : numpy.ndarray
        ``(K,)`` training mean squared errors averaged over trials.
    test_error : numpy.ndarray
        ``(K,)`` test mean squared errors averaged over trials.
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
    coefficient
        The fitted constant ``k``.
    alpha
        The fine-tuning-data exponent.
    beta
        The parameter exponent.
    """

    coefficient: float
    alpha: float
    beta: float

    def predict(self, D_F: npt.ArrayLike, N: npt.ArrayLike) -> FloatArray:
        """Return ``k D_F^alpha N^beta``.

        Parameters
        ----------
        D_F : array_like
            Fine-tuning tokens.
        N : array_like
            Non-embedding parameter counts, broadcast against ``D_F``.

        Returns
        -------
        numpy.ndarray
            Effective data transferred in tokens, of the broadcast shape.
        """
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
        """Return ``D'`` for ``unique`` tokens seen ``tokens / unique`` times in total.

        Parameters
        ----------
        unique : array_like
            Unique training tokens ``U``.
        tokens : array_like
            Total training tokens, repeats included, broadcast against ``unique``. Totals
            below ``unique`` count as one full pass.

        Returns
        -------
        numpy.ndarray
            Equivalent number of fresh tokens, of the broadcast shape.
        """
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
    N
        The parameter count minimizing total FLOPs.
    D
        The training tokens minimizing total FLOPs.
    train_flops
        Training compute, ``6 N D``.
    inference_flops
        Inference compute, ``2 N D_inf``.
    """

    loss: float
    inference_tokens: float
    N: float
    D: float
    train_flops: float
    inference_flops: float

    @property
    def total_flops(self) -> float:
        """Lifetime compute, the FLOPs of training plus those of serving.

        Returns
        -------
        float
            ``train_flops + inference_flops``.
        """
        return self.train_flops + self.inference_flops


@dataclass(frozen=True)
class GrokkingRun:
    """Accuracy and loss curves of one modular-addition run.

    Attributes
    ----------
    steps : numpy.ndarray
        ``(K,)`` the evaluated steps.
    train_acc : numpy.ndarray
        ``(K,)`` accuracies on the training pairs.
    val_acc : numpy.ndarray
        ``(K,)`` accuracies on the held-out pairs.
    train_loss : numpy.ndarray
        ``(K,)`` training cross-entropy losses.
    val_loss : numpy.ndarray
        ``(K,)`` held-out cross-entropy losses.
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

        Parameters
        ----------
        which : str
            ``"train"`` or ``"val"``.
        threshold : float
            Accuracy to reach, in ``[0, 1]``.

        Returns
        -------
        int
            Training step, or ``-1``.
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


@dataclass(frozen=True)
class EpochCurve:
    """Training and test error of one model against its training time.

    Attributes
    ----------
    times : numpy.ndarray
        ``(T,)`` gradient-flow times (learning rate times steps).
    train_error : numpy.ndarray
        ``(T,)`` training errors averaged over trials.
    test_error : numpy.ndarray
        ``(T,)`` noise-free test errors averaged over trials.
    """

    times: FloatArray
    train_error: FloatArray
    test_error: FloatArray


@dataclass(frozen=True)
class LargeBatchFit:
    """``S(B) = S_min (1 + B_crit / B)``: steps to a target loss against batch size.

    Attributes
    ----------
    min_steps : float
        ``S_min``, the steps needed with exact gradients.
    critical_batch : float
        ``B_crit``, the batch size that needs twice the minimum steps and examples.
    rmse : float
        Root-mean-square error of the fit in ``log S``.

    Examples
    --------
    >>> fit = LargeBatchFit(min_steps=10.0, critical_batch=64.0, rmse=0.0)
    >>> float(fit.steps(64)), float(fit.examples(64)), fit.min_examples
    (20.0, 1280.0, 640.0)
    """

    min_steps: float
    critical_batch: float
    rmse: float

    @property
    def min_examples(self) -> float:
        """Examples needed in the small-batch limit, ``S_min B_crit``.

        Returns
        -------
        float
            The fewest training examples that can reach the target, at any batch size.
        """
        return self.min_steps * self.critical_batch

    def steps(self, batch: npt.ArrayLike) -> FloatArray:
        """Return the steps to the target, ``S_min (1 + B_crit / B)``.

        Parameters
        ----------
        batch : array_like
            Batch sizes ``B > 0``, of any shape.

        Returns
        -------
        numpy.ndarray
            Steps, the shape of ``batch``.
        """
        B = np.asarray(batch, dtype=np.float64)
        return np.asarray(self.min_steps * (1 + self.critical_batch / B))

    def examples(self, batch: npt.ArrayLike) -> FloatArray:
        """Return the examples processed on the way to the target, ``B S(B)``.

        Parameters
        ----------
        batch : array_like
            Batch sizes ``B > 0``, of any shape.

        Returns
        -------
        numpy.ndarray
            Examples, the shape of ``batch``.
        """
        return np.asarray(np.asarray(batch, dtype=np.float64) * self.steps(batch))


@dataclass(frozen=True)
class ConstructiveFit:
    """Rosenfeld et al.'s error landscape over model size ``m`` and data size ``n``.

    ``e(m, n) = e0 |u / (u - i eta)|`` with ``u = n^(-alpha) + b m^(-beta) + c``: the
    random-guess level ``e0`` for small ``m`` or ``n``, and a sum of power laws for
    large ones.

    Attributes
    ----------
    e0 : float
        Error of random guessing, given to the fit.
    alpha : float
        Data exponent.
    beta : float
        Model-size exponent.
    b : float
        Scale of the model-size term, relative to the data term.
    c : float
        Constant left when both resources are unlimited.
    eta : float
        Value of ``u`` at which the error leaves the random-guess plateau.
    rmse : float
        Root-mean-square error of the fit in ``log e``.

    Examples
    --------
    >>> fit = ConstructiveFit(e0=2.0, alpha=0.5, beta=0.5, b=1.0, c=0.0, eta=1.0, rmse=0.0)
    >>> bool(1.9 < fit.predict(0.01, 0.01) < 2.0), round(float(fit.predict(1e4, 1e4)), 3)
    (True, 0.04)
    """

    e0: float
    alpha: float
    beta: float
    b: float
    c: float
    eta: float
    rmse: float

    def predict(self, m: npt.ArrayLike, n: npt.ArrayLike) -> FloatArray:
        """Return the error at model size ``m`` and data size ``n``.

        Parameters
        ----------
        m : array_like
            Model sizes ``m > 0``.
        n : array_like
            Data sizes ``n > 0``, broadcast against ``m``.

        Returns
        -------
        numpy.ndarray
            Errors, of the broadcast shape.
        """
        M, D = np.asarray(m, dtype=np.float64), np.asarray(n, dtype=np.float64)
        u = D**-self.alpha + self.b * M**-self.beta + self.c
        return np.asarray(self.e0 * u / np.hypot(u, self.eta))


@dataclass(frozen=True)
class RoutedFit:
    """Clark et al.'s law for models that route each input to one of ``E`` experts.

    ``log10 L = a log10 N + b log10 Eh + c log10 N log10 Eh + d``, where
    ``1 / Eh = 1 / (E - 1 + (1 / E_start - 1 / E_max)^(-1)) + 1 / E_max`` runs from
    ``E_start`` at one expert to ``E_max`` at infinitely many.

    Attributes
    ----------
    a : float
        Exponent of the parameters each input uses.
    b : float
        Exponent of the experts.
    c : float
        Interaction; positive when routing helps large models less.
    d : float
        Intercept.
    E_start : float
        Saturated expert count at ``E = 1``.
    E_max : float
        Saturated expert count as ``E`` grows.
    rmse : float
        Root-mean-square error of the fit in ``log10 L``.

    Examples
    --------
    >>> fit = RoutedFit(a=-0.1, b=-0.2, c=0.05, d=1.0, E_start=1.0, E_max=100.0, rmse=0.0)
    >>> round(float(fit.saturate(1)), 6), round(fit.cutoff)
    (1.0, 10000)
    >>> round(float(fit.effective_parameters(1e4, 64)))
    10000
    """

    a: float
    b: float
    c: float
    d: float
    E_start: float
    E_max: float
    rmse: float

    @property
    def cutoff(self) -> float:
        """Parameter count ``10^(-b / c)`` past which routing stops helping.

        Returns
        -------
        float
            The cutoff in parameters, or infinity if ``c`` is not positive.
        """
        return float(10 ** (-self.b / self.c)) if self.c > 0 else float("inf")

    def saturate(self, experts: npt.ArrayLike) -> FloatArray:
        """Return the saturated expert count ``Eh``.

        Parameters
        ----------
        experts : array_like
            Expert counts ``E >= 1``, of any shape.

        Returns
        -------
        numpy.ndarray
            Values between ``E_start`` and ``E_max``, the shape of ``experts``.
        """
        E = np.asarray(experts, dtype=np.float64)
        shift = 1 / (1 / self.E_start - 1 / self.E_max)
        return np.asarray(1 / (1 / (E - 1 + shift) + 1 / self.E_max))

    def predict(self, N: npt.ArrayLike, E: npt.ArrayLike) -> FloatArray:
        """Return the loss with ``N`` parameters per input and ``E`` experts.

        Parameters
        ----------
        N : array_like
            Parameters used per input, positive.
        E : array_like
            Expert counts ``E >= 1``, broadcast against ``N``.

        Returns
        -------
        numpy.ndarray
            Losses, of the broadcast shape.
        """
        n, e = np.log10(np.asarray(N, dtype=np.float64)), np.log10(self.saturate(E))
        return np.asarray(10 ** (self.a * n + self.b * e + self.c * n * e + self.d))

    def effective_parameters(self, N: npt.ArrayLike, E: npt.ArrayLike) -> FloatArray:
        """Return the size of the one-expert model with the same predicted loss.

        Parameters
        ----------
        N : array_like
            Parameters used per input, positive.
        E : array_like
            Expert counts ``E >= 1``, broadcast against ``N``.

        Returns
        -------
        numpy.ndarray
            Effective parameter counts, of the broadcast shape.
        """
        e1 = np.log10(self.E_start)
        log_loss = np.log10(self.predict(N, E))
        return np.asarray(10 ** ((log_loss - self.d - self.b * e1) / (self.a + self.c * e1)))


@dataclass(frozen=True)
class BrokenPowerLaw:
    """``y = a + b x^(-c0) prod_i (1 + (x / d_i)^(1 / f_i))^(-c_i f_i)``.

    A chain of power laws joined by smooth breaks. The exponent is ``-c0`` before the
    first break and changes by ``-c_i`` at ``x = d_i``, over a width of about ``f_i`` in
    ``log x``, so the curve may rise as well as fall.

    Attributes
    ----------
    a : float
        Limit that the power laws are added to.
    b : float
        Scale.
    c0 : float
        Exponent before the first break.
    c : numpy.ndarray
        ``(K,)`` changes of exponent.
    d : numpy.ndarray
        ``(K,)`` positions of the breaks, increasing.
    f : numpy.ndarray
        ``(K,)`` widths of the breaks; small is sharp.
    rmse : float
        Root-mean-square error of the fit in ``log y``.

    Examples
    --------
    >>> one = np.array([1.0])
    >>> law = BrokenPowerLaw(0.0, 1.0, 0.0, one, 100 * one, 0.1 * one, 0.0)
    >>> law.predict([1.0, 1e4]).round(4).tolist(), law.exponents.tolist()
    ([1.0, 0.01], [-0.0, -1.0])
    """

    a: float
    b: float
    c0: float
    c: FloatArray
    d: FloatArray
    f: FloatArray
    rmse: float

    @property
    def exponents(self) -> FloatArray:
        """Log-log slopes of ``y - a`` between the breaks.

        Returns
        -------
        ndarray
            One slope per segment, shape ``(K + 1,)``, from the smallest ``x`` to the largest.
        """
        return np.asarray(-self.c0 - np.concatenate([[0.0], np.cumsum(self.c)]))

    def predict(self, x: npt.ArrayLike) -> FloatArray:
        """Return the law at ``x``.

        Parameters
        ----------
        x : array_like
            Positive resource values, of any shape.

        Returns
        -------
        numpy.ndarray
            Metric values, the shape of ``x``.
        """
        lx = np.log(np.asarray(x, dtype=np.float64))
        soft = np.logaddexp(0.0, (lx[..., None] - np.log(self.d)) / self.f)
        return np.asarray(self.a + self.b * np.exp(-self.c0 * lx - soft @ (self.c * self.f)))


@dataclass(frozen=True)
class QuantaRun:
    """Which quanta a model has learned as its training data grow.

    Attributes
    ----------
    samples : numpy.ndarray
        ``(S,)`` training-set sizes, increasing.
    frequency : numpy.ndarray
        ``(K,)`` probability that an example needs each quantum, falling.
    learned : numpy.ndarray
        ``(S, K)`` share of trials in which each quantum is learned.
    loss : numpy.ndarray
        ``(S,)`` mean loss: the total frequency of the quanta not yet learned.
    """

    samples: FloatArray
    frequency: FloatArray
    learned: FloatArray
    loss: FloatArray


@dataclass(frozen=True)
class PrecisionFit:
    """``delta = C (D^gamma_D / N^gamma_N) exp(-P / gamma_post)``: loss added by quantization.

    Attributes
    ----------
    C : float
        Scale.
    gamma_D : float
        Exponent of the training tokens ``D``.
    gamma_N : float
        Exponent of the parameters ``N``.
    gamma_post : float
        Bits that divide the degradation by ``e``.
    rmse : float
        Root-mean-square error of the fit in ``log delta``.

    Examples
    --------
    >>> fit = PrecisionFit(C=1.0, gamma_D=0.5, gamma_N=0.5, gamma_post=2.0, rmse=0.0)
    >>> round(float(fit.predict(1e3, 1e5, 4) / fit.predict(1e3, 1e3, 4)), 6)
    10.0
    """

    C: float
    gamma_D: float
    gamma_N: float
    gamma_post: float
    rmse: float

    def predict(self, N: npt.ArrayLike, D: npt.ArrayLike, bits: npt.ArrayLike) -> FloatArray:
        """Return the added loss.

        Parameters
        ----------
        N : array_like
            Parameter counts, positive.
        D : array_like
            Training tokens, positive.
        bits : array_like
            Precision after training, in bits. The three broadcast together.

        Returns
        -------
        numpy.ndarray
            Degradation in nats, of the broadcast shape.
        """
        n, tokens = np.asarray(N, dtype=np.float64), np.asarray(D, dtype=np.float64)
        decay = np.exp(-np.asarray(bits, dtype=np.float64) / self.gamma_post)
        return np.asarray(self.C * tokens**self.gamma_D / n**self.gamma_N * decay)
