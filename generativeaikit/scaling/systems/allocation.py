"""Spending compute beyond Chinchilla: repeated data, inference demand and transfer.

Three corrections to "train ``N`` parameters on ``20 N`` fresh tokens":

* data run out, and repeated tokens are worth less each epoch (Muennighoff et al. 2023);
* a model that will serve many tokens should be smaller and trained longer (Sardana and
  Frankle 2023);
* pretraining on another distribution is worth a number of fine-tuning tokens that
  itself follows a power law (Hernandez et al. 2021).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit._validation import positive
from generativeaikit.scaling.core.base import (
    ChinchillaFit,
    FloatArray,
    InferenceOptimal,
    PowerLawFit,
    RepetitionFit,
    TransferFit,
)
from generativeaikit.scaling.utils.optimize import golden_section

__all__ = [
    "effective_data_transferred",
    "fit_repetition",
    "fit_transfer",
    "inference_optimal",
]


def fit_repetition(
    unique: npt.ArrayLike, tokens: npt.ArrayLike, loss: npt.ArrayLike, fresh: PowerLawFit
) -> RepetitionFit:
    """Fit Muennighoff et al.'s repetition scale ``R*`` to multi-epoch runs.

    ``fresh`` is ``L(D)`` fitted on single-epoch runs. A run that saw ``U`` unique tokens
    for ``D`` tokens in total is credited with ``D' = U + U R* (1 - exp(-R / R*))``
    effective tokens, ``R = D / U - 1``, and ``R*`` is chosen so ``fresh(D')`` matches the
    observed losses in ``log L``.

    Parameters
    ----------
    unique, tokens, loss
        One entry per multi-epoch run.
    fresh
        The fresh-data curve.

    Returns
    -------
    RepetitionFit
        ``R*`` and the fit's log-loss RMSE.

    References
    ----------
    Muennighoff, N. et al. (2023). Scaling data-constrained language models. *NeurIPS* 36,
    eq. 5. arXiv:2305.16264.

    Examples
    --------
    >>> fresh = PowerLawFit(1.0, 10.0, 0.3, 0.0)
    >>> true = RepetitionFit(5.0, 0.0)
    >>> U, D = np.full(4, 1e4), np.array([2e4, 4e4, 1e5, 3e5])
    >>> fit = fit_repetition(U, D, fresh.predict(true.effective_tokens(U, D)), fresh)
    >>> round(fit.R_star, 4)
    5.0
    """
    U = np.asarray(unique, dtype=np.float64).ravel()
    D = np.asarray(tokens, dtype=np.float64).ravel()
    ly = np.log(np.asarray(loss, dtype=np.float64).ravel())
    if not U.shape == D.shape == ly.shape or U.size == 0:
        raise ValueError("unique, tokens and loss must be non-empty and the same length")
    if np.any(U <= 0) or np.any(D < U):
        raise ValueError("need 0 < unique <= tokens")

    def rmse(log_r: float) -> float:
        pred = fresh.predict(RepetitionFit(float(np.exp(log_r)), 0.0).effective_tokens(U, D))
        return float(np.sqrt(np.mean((np.log(pred) - ly) ** 2)))

    log_r = golden_section(rmse, np.log(1e-2), np.log(1e4))
    return RepetitionFit(float(np.exp(log_r)), rmse(log_r))


def inference_optimal(fit: ChinchillaFit, loss: float, inference_tokens: float) -> InferenceOptimal:
    """The ``(N, D)`` reaching ``loss`` for the fewest training plus inference FLOPs.

    For each ``N`` the loss target fixes ``D = (B / (loss - E - A N^-alpha))^(1/beta)``;
    the total ``6 N D + 2 N D_inf`` is then minimized over ``log N`` by golden-section
    search. With ``D_inf = 0`` this is the Chinchilla optimum for the same loss.

    Parameters
    ----------
    fit
        The loss model.
    loss
        Target loss, above ``fit.E``.
    inference_tokens
        Lifetime inference tokens ``D_inf`` (non-negative).

    Returns
    -------
    InferenceOptimal
        The allocation.

    References
    ----------
    Sardana, N. and Frankle, J. (2023). Beyond Chinchilla-optimal: accounting for inference
    in language model scaling laws. arXiv:2401.00448. Published at *ICML* 2024.

    Examples
    --------
    >>> fit = ChinchillaFit(1.69, 406.4, 410.7, 0.34, 0.28, 0.0)
    >>> a = inference_optimal(fit, 2.2, 0.0)
    >>> N, D = fit.optimal(6 * a.N * a.D)
    >>> abs(a.N / float(N) - 1) < 1e-4
    True
    >>> b = inference_optimal(fit, 2.2, 1e13)
    >>> bool(b.N < a.N and b.D > a.D)
    True
    """
    if not loss > fit.E:
        raise ValueError("loss must exceed the irreducible loss E")
    if not inference_tokens >= 0:
        raise ValueError("inference_tokens must be non-negative")
    gap = loss - fit.E
    # smallest N that can reach the target with infinite data
    log_n_min = np.log(fit.A / gap) / fit.alpha

    def tokens(log_n: float) -> float:
        rest = gap - fit.A * np.exp(-fit.alpha * log_n)
        return float((fit.B / rest) ** (1.0 / fit.beta))

    def total(log_n: float) -> float:
        n = float(np.exp(log_n))
        return float(np.log(n * (6.0 * tokens(log_n) + 2.0 * inference_tokens)))

    log_n = golden_section(total, log_n_min + 1e-9, log_n_min + 40.0)
    N, D = float(np.exp(log_n)), tokens(log_n)
    return InferenceOptimal(
        loss, float(inference_tokens), N, D, 6 * N * D, 2 * N * inference_tokens
    )


def effective_data_transferred(
    finetune_tokens: npt.ArrayLike, finetuned_loss: npt.ArrayLike, scratch: PowerLawFit
) -> FloatArray:
    """Return ``D_T = D_E - D_F``: the tokens pretraining was worth.

    ``scratch`` is ``L(D)`` for the same model trained from scratch on the target
    distribution, and ``D_E`` is the data it would need to match the fine-tuned loss.
    ``D_T`` is ``inf`` where the fine-tuned model beats the scratch curve's floor.

    Parameters
    ----------
    finetune_tokens : array_like
        ``D_F``, the tokens of the target distribution used for fine-tuning.
    finetuned_loss : array_like
        Loss reached after fine-tuning, broadcast against ``finetune_tokens``.
    scratch : PowerLawFit
        Loss against tokens when training from scratch.

    Returns
    -------
    numpy.ndarray
        ``D_T`` in tokens, of the broadcast shape. Negative where pretraining hurt.

    Examples
    --------
    >>> scratch = PowerLawFit(0.0, 10.0, 0.5, 0.0)
    >>> effective_data_transferred([100.0], scratch.predict(400.0), scratch).tolist()
    [300.0]
    """
    D_F = np.asarray(finetune_tokens, dtype=np.float64)
    return np.asarray(scratch.inverse(finetuned_loss) - D_F)


def fit_transfer(D_F: npt.ArrayLike, N: npt.ArrayLike, D_T: npt.ArrayLike) -> TransferFit:
    """Fit ``D_T = k D_F^alpha N^beta`` by least squares on ``log D_T``.

    Parameters
    ----------
    D_F, N, D_T
        Positive fine-tuning tokens, parameters and transferred tokens (at least 3 runs).

    Returns
    -------
    TransferFit
        The fit.

    References
    ----------
    Hernandez, D., Kaplan, J., Henighan, T. and McCandlish, S. (2021). Scaling laws for
    transfer. arXiv:2102.01293, eq. 1.1.

    Examples
    --------
    >>> D_F, N = np.meshgrid([1e3, 1e4, 1e5], [1e4, 1e5])
    >>> fit = fit_transfer(D_F, N, 2.0 * D_F**0.2 * N**0.4)
    >>> round(fit.coefficient, 6), round(fit.alpha, 6), round(fit.beta, 6)
    (2.0, 0.2, 0.4)
    """
    cols = [np.asarray(v, dtype=np.float64).ravel() for v in (D_F, N, D_T)]
    if not cols[0].shape == cols[1].shape == cols[2].shape or cols[0].size < 3:
        raise ValueError("D_F, N and D_T must have the same length, at least 3")
    for name, c in zip(("D_F", "N", "D_T"), cols, strict=True):
        if not np.all(np.isfinite(c)):
            raise ValueError(f"{name} must be finite")
        positive(float(np.min(c)), name)
    X = np.column_stack([np.ones(cols[0].size), np.log(cols[0]), np.log(cols[1])])
    lk, alpha, beta = np.linalg.lstsq(X, np.log(cols[2]), rcond=None)[0]
    return TransferFit(float(np.exp(lk)), float(alpha), float(beta))
