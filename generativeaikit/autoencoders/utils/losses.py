"""Differentiable losses on :class:`~generativeaikit.neural.Tensor` shared by the trained models."""

from __future__ import annotations

from ... import neural as nn
from ..core.base import FloatArray

__all__ = ["bernoulli_nll", "gaussian_kl", "squared_error"]


def bernoulli_nll(logits: nn.Tensor, target: FloatArray) -> nn.Tensor:
    """The per-row :math:`-\\log p(x \\mid \\text{logits})` of Bernoulli pixels, summed.

    Computed stably as :math:`\\max(l, 0) - l x + \\log(1 + e^{-|l|})`, which also accepts
    grey targets in ``[0, 1]`` (cross-entropy).

    Parameters
    ----------
    logits : Tensor
        ``(n, d)`` log-odds that each pixel is 1.
    target : numpy.ndarray
        ``(n, d)`` pixels in ``[0, 1]``.

    Returns
    -------
    Tensor
        ``(n,)`` negative log-likelihoods in nats.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> out = bernoulli_nll(nn.Tensor(np.zeros((1, 3))), np.ones((1, 3)))
    >>> bool(abs(out.data[0] - 3 * np.log(2)) < 1e-12)
    True
    """
    relu_pos, relu_neg = nn.relu(logits), nn.relu(-logits)
    soft = nn.log(1.0 + nn.exp(-(relu_pos + relu_neg)))
    out: nn.Tensor = (relu_pos - logits * target + soft).sum(axis=-1)
    return out


def squared_error(output: nn.Tensor, target: FloatArray) -> nn.Tensor:
    """The per-row sum of squared errors.

    Parameters
    ----------
    output : Tensor
        ``(n, d)`` predictions.
    target : numpy.ndarray
        ``(n, d)`` values to match.

    Returns
    -------
    Tensor
        ``(n,)`` errors, summed over the ``d`` features.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> squared_error(nn.Tensor(np.ones((2, 2))), np.zeros((2, 2))).data.tolist()
    [2.0, 2.0]
    """
    out: nn.Tensor = ((output - target) ** 2).sum(axis=-1)
    return out


def gaussian_kl(mean: nn.Tensor, log_var: nn.Tensor) -> nn.Tensor:
    """The per-row :math:`\\mathrm{KL}(\\mathcal N(\\mu, \\operatorname{diag}\\sigma^2) \\,\\|\\,
    \\mathcal N(0, I))` in closed form (Kingma and Welling 2014, appendix B).

    :math:`\\tfrac12 \\sum_j (\\mu_j^2 + \\sigma_j^2 - \\log \\sigma_j^2 - 1)`.

    Parameters
    ----------
    mean : Tensor
        ``(n, k)`` means :math:`\\mu`.
    log_var : Tensor
        ``(n, k)`` log-variances :math:`\\log \\sigma^2`.

    Returns
    -------
    Tensor
        ``(n,)`` divergences in nats.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> gaussian_kl(nn.Tensor(np.zeros((1, 4))), nn.Tensor(np.zeros((1, 4)))).data.tolist()
    [0.0]
    """
    out: nn.Tensor = 0.5 * (mean**2 + nn.exp(log_var) - log_var - 1.0).sum(axis=-1)
    return out
