"""Domain-adversarial training (Ganin and Lempitsky 2015; Ganin et al. 2016).

A feature extractor ``G_f`` feeds a label classifier ``G_y``, trained on labelled *source*
data, and a domain classifier ``G_d``, which tells source features from unlabelled *target*
features. The features are trained against the domain classifier, so they seek the saddle
point of

.. math::

    E(\\theta_f, \\theta_y, \\theta_d) = L_y(\\theta_f, \\theta_y)
    - \\lambda L_d(\\theta_f, \\theta_d).

The **gradient reversal layer** turns this into ordinary backpropagation: it is the
identity going forward and multiplies the gradient by ``-lambda`` going backward.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.adversarial.core.base import DomainAdaptation
from generativeaikit.constants import DEFAULT_SEED

__all__ = ["DomainAdversarialNet", "grad_reverse", "reversal_schedule", "train_domain_adversarial"]

Array = npt.NDArray[np.float64]


def grad_reverse(x: nn.Tensor, strength: float = 1.0) -> nn.Tensor:
    """The gradient reversal layer: ``x`` forward, ``-strength * gradient`` backward.

    Parameters
    ----------
    x : ~generativeaikit.neural.Tensor
        Features, of any shape.
    strength : float
        The factor ``lambda``; 0 stops the gradient.

    Returns
    -------
    ~generativeaikit.neural.Tensor
        A tensor equal to `x`.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> x = nn.Tensor([1.0, 2.0], requires_grad=True)
    >>> (grad_reverse(x, 0.5) * nn.Tensor([1.0, 3.0])).sum().backward()
    >>> x.grad.tolist()
    [-0.5, -1.5]
    """
    return nn.Tensor.from_op(x.data.copy(), (x,), lambda g: (-strength * g,))


def reversal_schedule(progress: float, sharpness: float = 10.0) -> float:
    """The factor ``2 / (1 + exp(-sharpness * progress)) - 1``, which grows from 0 to nearly 1.

    Ganin and Lempitsky (2015) raise ``lambda`` this way, so that the noisy domain
    classifier of the first steps does not disturb the features.

    Parameters
    ----------
    progress : float
        Fraction of the training done, from 0 to 1.
    sharpness : float
        Speed of the rise; the paper uses 10.

    Returns
    -------
    float

    Examples
    --------
    >>> reversal_schedule(0.0)
    0.0
    """
    return float(2 / (1 + np.exp(-sharpness * progress)) - 1)


class DomainAdversarialNet(nn.Module):
    """Shared features with a label head and a domain head behind a gradient reversal.

    Parameters
    ----------
    in_dim : int
        Input dimension.
    num_classes : int
        Number of labels.
    hidden : int
        Width of the two feature layers and of each head's hidden layer.
    rng : Generator or int
        Initialization seed.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> net = DomainAdversarialNet(2, 3, hidden=8, rng=0)
    >>> x = nn.Tensor(np.zeros((5, 2)))
    >>> net(x).shape, net.domain_logits(x, 1.0).shape
    ((5, 3), (5,))
    """

    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        hidden: int = 32,
        rng: np.random.Generator | int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        gen = np.random.default_rng(rng)
        self.extractor = nn.MLP([in_dim, hidden, hidden], "relu", rng=gen)
        self.label_head = nn.MLP([hidden, hidden, num_classes], "relu", rng=gen)
        self.domain_head = nn.MLP([hidden, hidden, 1], "relu", rng=gen)

    def features(self, x: nn.Tensor) -> nn.Tensor:
        """The shared features.

        Parameters
        ----------
        x : ~generativeaikit.neural.Tensor
            ``(B, in_dim)`` inputs.

        Returns
        -------
        ~generativeaikit.neural.Tensor
            ``(B, hidden)`` features.
        """
        return nn.relu(self.extractor(x))

    def forward(self, x: nn.Tensor) -> nn.Tensor:
        """Label logits.

        Parameters
        ----------
        x : ~generativeaikit.neural.Tensor
            ``(B, in_dim)`` inputs.

        Returns
        -------
        ~generativeaikit.neural.Tensor
            ``(B, num_classes)`` logits.
        """
        out: nn.Tensor = self.label_head(self.features(x))
        return out

    def domain_logits(self, x: nn.Tensor, strength: float) -> nn.Tensor:
        """Logits of "this input is from the target", with the reversed gradient.

        Parameters
        ----------
        x : ~generativeaikit.neural.Tensor
            ``(B, in_dim)`` inputs.
        strength : float
            The factor of :func:`grad_reverse`.

        Returns
        -------
        ~generativeaikit.neural.Tensor
            ``(B,)`` logits.
        """
        out: nn.Tensor = self.domain_head(grad_reverse(self.features(x), strength))
        return out.reshape(-1)


def train_domain_adversarial(
    source_x: npt.ArrayLike,
    source_y: npt.ArrayLike,
    target_x: npt.ArrayLike,
    *,
    strength: float = 1.0,
    hidden: int = 32,
    steps: int = 600,
    batch: int = 64,
    lr: float = 3e-3,
    seed: int = DEFAULT_SEED,
) -> DomainAdaptation:
    """Fit a classifier on labelled source data and unlabelled target data.

    Parameters
    ----------
    source_x : array_like
        ``(N, d)`` source inputs.
    source_y : array_like of int
        ``(N,)`` source labels, from 0.
    target_x : array_like
        ``(M, d)`` target inputs; their labels are never seen.
    strength : float
        Final reversal factor, reached along :func:`reversal_schedule`. With 0 the
        features ignore the domain classifier: this is the source-only baseline.
    hidden : int
        Width of the :class:`DomainAdversarialNet`.
    steps : int
        Adam steps.
    batch : int
        Batch size in each domain.
    lr : float
        Learning rate.
    seed : int
        Seed of the initialization and the batches.

    Returns
    -------
    DomainAdaptation

    Raises
    ------
    ValueError
        ``source_x`` and ``source_y`` differ in length, or the two domains in dimension.

    Examples
    --------
    >>> from generativeaikit import datasets
    >>> s, t = datasets.moons(100, seed=0), datasets.moons(100, seed=1)
    >>> fit = train_domain_adversarial(s.x, s.labels, t.x + 0.1, steps=3)
    >>> fit.label_losses.shape, fit.predict(t.x).shape
    ((3,), (100,))
    """
    xs, xt = np.asarray(source_x, dtype=float), np.asarray(target_x, dtype=float)
    ys = np.asarray(source_y, dtype=np.int64)
    if len(xs) != len(ys):
        raise ValueError("source_x and source_y must have the same length")
    if xs.ndim != 2 or xt.ndim != 2 or xs.shape[1] != xt.shape[1]:
        raise ValueError("source_x and target_x must be (N, d) and (M, d)")
    _validation.integer(steps, "steps", minimum=1)
    _validation.integer(batch, "batch", minimum=1)
    rng = np.random.default_rng(seed)
    net = DomainAdversarialNet(xs.shape[1], int(np.max(ys)) + 1, hidden, rng=rng)
    opt = nn.Adam(net.parameters(), lr=lr)
    label_losses, domain_losses = np.zeros(steps), np.zeros(steps)
    for step in range(steps):
        i, j = rng.integers(len(xs), size=batch), rng.integers(len(xt), size=batch)
        factor = strength * reversal_schedule(step / steps)
        source, target = nn.Tensor(xs[i]), nn.Tensor(xt[j])
        label_loss = nn.cross_entropy(net(source), ys[i])
        domain_loss = 0.5 * (
            nn.mean(nn.softplus(net.domain_logits(source, factor)))
            + nn.mean(nn.softplus(-net.domain_logits(target, factor)))
        )
        net.zero_grad()
        (label_loss + domain_loss).backward()
        opt.step()
        label_losses[step], domain_losses[step] = label_loss.item(), domain_loss.item()
    return DomainAdaptation(network=net, label_losses=label_losses, domain_losses=domain_losses)
