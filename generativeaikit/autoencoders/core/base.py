"""Frozen result dataclasses shared by :mod:`generativeaikit.autoencoders`.

Energy-based models (Boltzmann machines, RBMs, deep belief nets and Helmholtz machines)
are frozen dataclasses of NumPy parameters: training returns a new model inside a result.
Models trained with :mod:`generativeaikit.neural` (autoencoders, VAEs, VQ-VAEs and masked
autoencoders) are :class:`~generativeaikit.neural.Module` objects; their training functions update
the module in place and return the curves as a frozen record.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

__all__ = [
    "AutoencoderTraining",
    "BarsDistribution",
    "BoltzmannMachine",
    "BoltzmannTraining",
    "ConditionalVAETraining",
    "DBN",
    "DBNTraining",
    "HelmholtzMachine",
    "HelmholtzTraining",
    "LadderTraining",
    "MAETraining",
    "PPCA",
    "PriorTraining",
    "RBM",
    "RBMGradient",
    "RBMTraining",
    "SparseCoding",
    "SpriteImages",
    "TopicSentences",
    "VAETraining",
    "VQTraining",
    "WAETraining",
]

if TYPE_CHECKING:
    IntArray = npt.NDArray[np.int64]
    FloatArray = npt.NDArray[np.float64]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    IntArray = FloatArray = np.ndarray


@dataclass(frozen=True)
class BoltzmannMachine:
    """A Boltzmann machine over binary units, the visible ones first.

    The energy of a joint state :math:`s \\in \\{0, 1\\}^n` is
    :math:`E(s) = -\\tfrac12 s^\\top W s - b^\\top s`.

    Attributes
    ----------
    weights : numpy.ndarray
        Symmetric ``(n, n)`` couplings with a zero diagonal; zero where ``mask`` is false.
    bias : numpy.ndarray
        The ``(n,)`` unit biases.
    n_visible : int
        The first ``n_visible`` units are visible, the rest hidden.
    mask : numpy.ndarray
        Symmetric boolean ``(n, n)`` connectivity; learning never touches a masked weight.
    """

    weights: FloatArray
    bias: FloatArray
    n_visible: int
    mask: npt.NDArray[np.bool_]

    @property
    def n_units(self) -> int:
        """The total number of units, visible plus hidden."""
        return int(self.bias.shape[0])


@dataclass(frozen=True)
class BoltzmannTraining:
    """The record of :func:`~generativeaikit.autoencoders.train_boltzmann`.

    Attributes
    ----------
    machine : BoltzmannMachine
        The trained machine.
    steps : numpy.ndarray
        The steps at which ``log_likelihood`` was measured.
    log_likelihood : numpy.ndarray
        The exact mean log-likelihood of the data, in nats, at each logged step.
    """

    machine: BoltzmannMachine
    steps: IntArray
    log_likelihood: FloatArray


@dataclass(frozen=True)
class RBM:
    """A restricted Boltzmann machine (harmonium): no visible-visible or hidden-hidden links.

    :math:`E(v, h) = -v^\\top W h - b^\\top v - c^\\top h`.

    Attributes
    ----------
    weights : numpy.ndarray
        The ``(n_visible, n_hidden)`` couplings :math:`W`.
    visible_bias : numpy.ndarray
        :math:`b`, shape ``(n_visible,)``.
    hidden_bias : numpy.ndarray
        :math:`c`, shape ``(n_hidden,)``.
    """

    weights: FloatArray
    visible_bias: FloatArray
    hidden_bias: FloatArray

    @property
    def n_visible(self) -> int:
        """The number of visible units, the rows of ``weights``."""
        return int(self.weights.shape[0])

    @property
    def n_hidden(self) -> int:
        """The number of hidden units, the columns of ``weights``."""
        return int(self.weights.shape[1])


@dataclass(frozen=True)
class RBMGradient:
    """A log-likelihood gradient (ascent direction) for each :class:`RBM` parameter.

    Attributes
    ----------
    weights, visible_bias, hidden_bias : numpy.ndarray
        Shaped like the corresponding :class:`RBM` fields.
    """

    weights: FloatArray
    visible_bias: FloatArray
    hidden_bias: FloatArray


@dataclass(frozen=True)
class RBMTraining:
    """The record of :func:`~generativeaikit.autoencoders.train_rbm`.

    Attributes
    ----------
    rbm : RBM
        The trained machine.
    steps : numpy.ndarray
        The steps at which ``log_likelihood`` was measured.
    log_likelihood : numpy.ndarray
        The exact mean log-likelihood of the training data at each logged step, in nats.
    """

    rbm: RBM
    steps: IntArray
    log_likelihood: FloatArray


@dataclass(frozen=True)
class DBN:
    """A deep belief net: a top RBM over directed sigmoid layers.

    ``layers[0]`` connects the data to the first hidden layer, ``layers[-1]`` is the
    undirected top RBM. The lower layers generate top-down with
    :math:`p(h_{l-1} = 1 \\mid h_l) = \\sigma(W_l h_l + b_l)` and recognise bottom-up
    with :math:`q(h_l = 1 \\mid h_{l-1}) = \\sigma(W_l^\\top h_{l-1} + c_l)`.

    Attributes
    ----------
    layers : tuple of RBM
        One RBM per pair of adjacent layers, bottom first.
    """

    layers: tuple[RBM, ...]


@dataclass(frozen=True)
class DBNTraining:
    """The record of :func:`~generativeaikit.autoencoders.greedy_pretrain`.

    Attributes
    ----------
    dbn : DBN
        The stacked net.
    layer_curves : tuple of RBMTraining
        The training record of each layer in turn, bottom first.
    """

    dbn: DBN
    layer_curves: tuple[RBMTraining, ...]


@dataclass(frozen=True)
class HelmholtzMachine:
    """A Helmholtz machine: a sigmoid belief net and its recognition net.

    Layer sizes run bottom-up, ``sizes[0]`` being the data. The generative net has a
    factorial top prior :math:`p(h_L = 1) = \\sigma(\\text{top_bias})` and
    :math:`p(h_{l} = 1 \\mid h_{l+1}) = \\sigma(G_l h_{l+1} + g_l)`; the recognition net has
    :math:`q(h_{l+1} = 1 \\mid h_l) = \\sigma(R_l h_l + r_l)`.

    Attributes
    ----------
    generative_weights : tuple of numpy.ndarray
        :math:`G_l` of shape ``(sizes[l], sizes[l + 1])``.
    generative_bias : tuple of numpy.ndarray
        :math:`g_l` of shape ``(sizes[l],)``.
    top_bias : numpy.ndarray
        The logits of the top prior, shape ``(sizes[-1],)``.
    recognition_weights : tuple of numpy.ndarray
        :math:`R_l` of shape ``(sizes[l + 1], sizes[l])``.
    recognition_bias : tuple of numpy.ndarray
        :math:`r_l` of shape ``(sizes[l + 1],)``.
    """

    generative_weights: tuple[FloatArray, ...]
    generative_bias: tuple[FloatArray, ...]
    top_bias: FloatArray
    recognition_weights: tuple[FloatArray, ...]
    recognition_bias: tuple[FloatArray, ...]

    @property
    def sizes(self) -> tuple[int, ...]:
        """The number of units in each layer, from the data layer up to the top hidden layer."""
        return tuple(int(g.shape[0]) for g in self.generative_weights) + (
            int(self.top_bias.shape[0]),
        )


@dataclass(frozen=True)
class HelmholtzTraining:
    """The record of :func:`~generativeaikit.autoencoders.wake_sleep`.

    Attributes
    ----------
    machine : HelmholtzMachine
        The trained machine.
    steps : numpy.ndarray
        The steps at which the divergence was measured.
    kl_bits : numpy.ndarray
        :math:`\\mathrm{KL}(p_\\text{data} \\,\\|\\, p_\\text{model})` in bits at each logged
        step, computed exactly by enumeration.
    """

    machine: HelmholtzMachine
    steps: IntArray
    kl_bits: FloatArray


@dataclass(frozen=True)
class AutoencoderTraining:
    """The loss curve of :func:`~generativeaikit.autoencoders.train_autoencoder`.

    Attributes
    ----------
    losses : numpy.ndarray
        The minibatch loss at every step.
    final_loss : float
        The loss on the whole (clean) training set after training.
    """

    losses: FloatArray
    final_loss: float


@dataclass(frozen=True)
class VAETraining:
    """The curves of :func:`~generativeaikit.autoencoders.train_vae` and
    :func:`~generativeaikit.autoencoders.train_text_vae`.

    Attributes
    ----------
    losses : numpy.ndarray
        The minibatch objective at every step (negative ELBO, or negative IWAE bound).
    reconstruction : numpy.ndarray
        The minibatch :math:`-\\mathbb{E}_q \\log p(x \\mid z)` at every step, in nats.
    kl : numpy.ndarray
        The minibatch :math:`\\mathrm{KL}(q(z \\mid x) \\,\\|\\, p(z))` at every step, in nats.
    beta : numpy.ndarray
        The KL weight used at every step.
    """

    losses: FloatArray
    reconstruction: FloatArray
    kl: FloatArray
    beta: FloatArray


@dataclass(frozen=True)
class VQTraining:
    """The curves of :func:`~generativeaikit.autoencoders.train_vqvae`.

    Attributes
    ----------
    losses : numpy.ndarray
        The total minibatch loss at every step.
    reconstruction : numpy.ndarray
        The reconstruction term at every step.
    perplexity : numpy.ndarray
        The codebook perplexity of each minibatch: ``exp`` of the entropy of code usage.
    usage : numpy.ndarray
        How often each code is chosen on the whole training set after training,
        shape ``(levels, codebook_size)``.
    """

    losses: FloatArray
    reconstruction: FloatArray
    perplexity: FloatArray
    usage: IntArray


@dataclass(frozen=True)
class PriorTraining:
    """The curve of :func:`~generativeaikit.autoencoders.train_code_prior`.

    Attributes
    ----------
    losses : numpy.ndarray
        The minibatch cross-entropy in nats per code at every step.
    nll : float
        The mean negative log-likelihood of the training codes, in nats per image.
    """

    losses: FloatArray
    nll: float


@dataclass(frozen=True)
class MAETraining:
    """The curve of :func:`~generativeaikit.autoencoders.train_mae`.

    Attributes
    ----------
    losses : numpy.ndarray
        The mean squared error on the masked patches of each minibatch.
    mask_ratio : float
        The fraction of patches hidden from the encoder.
    """

    losses: FloatArray
    mask_ratio: float


@dataclass(frozen=True)
class BarsDistribution:
    """The exact distribution of the bars problem of :func:`~generativeaikit.autoencoders.bars`.

    Attributes
    ----------
    patterns : numpy.ndarray
        Every image with nonzero probability, flattened, shape ``(m, size * size)``.
    probabilities : numpy.ndarray
        Their probabilities, shape ``(m,)``, summing to one.
    """

    patterns: FloatArray
    probabilities: FloatArray

    @property
    def entropy_bits(self) -> float:
        """The entropy in bits, the shortest possible average code length for the images."""
        p = self.probabilities
        return float(-(p * np.log2(p)).sum())


@dataclass(frozen=True)
class SpriteImages:
    """Images of one soft blob with three independent generating factors.

    Attributes
    ----------
    images : numpy.ndarray
        ``(n, size, size)`` grey images in ``[0, 1]``.
    factors : numpy.ndarray
        ``(n, 3)`` integer factor levels: column, row and scale, in that order.
    levels : tuple of int
        The number of levels of each factor.
    """

    images: FloatArray
    factors: IntArray
    levels: tuple[int, ...]


@dataclass(frozen=True)
class TopicSentences:
    """Sentences generated from a few topics, each with its own vocabulary.

    Token ``0`` is padding, ``1`` the start symbol and ``2`` the end symbol.

    Attributes
    ----------
    tokens : numpy.ndarray
        ``(n, length)`` token ids: start, words, end, then padding.
    topics : numpy.ndarray
        ``(n,)`` the topic of each sentence.
    vocab : tuple of str
        The token strings.
    """

    tokens: IntArray
    topics: IntArray
    vocab: tuple[str, ...]

    def decode(self, ids: IntArray) -> str:
        """Render one sentence of token ids as text.

        Parameters
        ----------
        ids : numpy.ndarray
            ``(length,)`` token ids, e.g. one row of ``tokens``.

        Returns
        -------
        str
            The words joined by spaces, without the padding, start and end
            symbols.
        """
        return " ".join(self.vocab[int(i)] for i in ids if int(i) > 2)


@dataclass(frozen=True)
class SparseCoding:
    """A dictionary learned by :func:`~generativeaikit.autoencoders.train_sparse_coding`.

    Attributes
    ----------
    dictionary : numpy.ndarray
        ``(k, d)`` atoms of unit length, one per row.
    penalty : float
        The weight of the L1 penalty used in training.
    losses : numpy.ndarray
        The minibatch objective (half the squared error plus the penalty) at every step.
    """

    dictionary: FloatArray
    penalty: float
    losses: FloatArray


@dataclass(frozen=True)
class PPCA:
    """A probabilistic PCA model, :math:`x \\sim \\mathcal N(\\mu, W W^\\top + \\sigma^2 I)`.

    Attributes
    ----------
    weights : numpy.ndarray
        The ``(d, k)`` map :math:`W` from latents to features.
    mean : numpy.ndarray
        The ``(d,)`` mean of the features.
    noise_var : float
        The noise variance :math:`\\sigma^2`, the same for every feature.
    """

    weights: FloatArray
    mean: FloatArray
    noise_var: float


@dataclass(frozen=True)
class ConditionalVAETraining:
    """The curves of :func:`~generativeaikit.autoencoders.train_conditional_vae`.

    Attributes
    ----------
    losses : numpy.ndarray
        The minibatch loss at every step, unlabelled term included.
    bound : numpy.ndarray
        The bound on :math:`\\log p(x, y)` of the labelled minibatch, in nats.
    cross_entropy : numpy.ndarray
        The classifier's cross-entropy on the labelled minibatch, in nats.
    """

    losses: FloatArray
    bound: FloatArray
    cross_entropy: FloatArray


@dataclass(frozen=True)
class WAETraining:
    """The curves of :func:`~generativeaikit.autoencoders.train_wae`.

    Attributes
    ----------
    reconstruction : numpy.ndarray
        The minibatch reconstruction loss at every step.
    prior_matching : numpy.ndarray
        The unweighted prior-matching term at every step: the squared discrepancy
        (``"mmd"``) or the loss of fooling the critic (``"adversarial"``).
    """

    reconstruction: FloatArray
    prior_matching: FloatArray


@dataclass(frozen=True)
class LadderTraining:
    """The curves of :func:`~generativeaikit.autoencoders.train_ladder_vae`, in nats.

    Attributes
    ----------
    reconstruction : numpy.ndarray
        The minibatch reconstruction loss at every step.
    kl : numpy.ndarray
        ``(steps, layers)`` information costs of the latent layers, from the bottom up.
    """

    reconstruction: FloatArray
    kl: FloatArray
