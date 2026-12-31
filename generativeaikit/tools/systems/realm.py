r"""REALM: training the retriever through the language model's own loss.

The document :math:`z` that helps to answer :math:`x` is a hidden variable, summed out:

.. math::

   p(y \mid x) = \sum_z p(z \mid x)\, p(y \mid x, z), \qquad
   p(z \mid x) \propto \exp f(x, z) .

No label ever says which document is relevant. The gradient of :math:`\log p(y \mid x)`
raises the score of each document by

.. math::

   r(z) = \left[ \frac{p(y \mid x, z)}{p(y \mid x)} - 1 \right] p(z \mid x) ,

which is positive exactly when the document predicts the answer better than the average of
what is retrieved now.

The knowledge here is a small encyclopedia whose articles are found by a key of two words
and state one value. Queries use other words for the same keys.

References
----------
K. Guu, K. Lee, Z. Tung, P. Pasupat and M.-W. Chang, "Retrieval augmented language model
pre-training", *ICML*, PMLR 119, 3929-3938, 2020.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation, neural
from generativeaikit.neural import Tensor
from generativeaikit.tools.core.base import FloatArray, IntArray
from generativeaikit.tools.utils import as_rng

__all__ = ["RealmModel", "document_gain", "train_realm"]


def document_gain(prior: npt.ArrayLike, likelihood: npt.ArrayLike) -> FloatArray:
    """How much the marginal likelihood pushes the score of each document.

    It is :math:`r(z)` above, equal to the posterior of the document minus its prior.

    Parameters
    ----------
    prior : array_like
        Retrieval probabilities :math:`p(z | x)`, shape ``(..., D)``, summing to 1.
    likelihood : array_like
        Probability of the right answer given each document, same shape.

    Returns
    -------
    numpy.ndarray
        The gradient of :math:`\\log p(y | x)` with respect to the scores; sums to 0.

    Examples
    --------
    >>> document_gain([0.5, 0.25, 0.25], [0.1, 0.9, 0.1]).round(3).tolist()
    [-0.333, 0.5, -0.167]
    """
    p, like = np.asarray(prior, dtype=np.float64), np.asarray(likelihood, dtype=np.float64)
    out: FloatArray = p * (like / (p * like).sum(axis=-1, keepdims=True) - 1)
    return out


class RealmModel(neural.Module):
    """A retriever over ``n_keys ** 2`` articles and a reader of the article's value.

    Article ``i`` has the key words ``(i // n_keys, i % n_keys)``. The retriever embeds the
    words of a query and those of an article with separate tables and scores the pair by an
    inner product. The reader predicts the answer from the value that the article states.

    Parameters
    ----------
    n_keys : int, default 8
        Choices for each of the two key words.
    n_values : int, default 8
        Number of possible values.
    dim : int, default 16
        Width of the embeddings.
    seed : int, default 0
        Seed of the initial weights.

    Examples
    --------
    >>> m = RealmModel()
    >>> m.log_prior(np.arange(3)).shape
    (3, 64)
    """

    def __init__(self, n_keys: int = 8, n_values: int = 8, dim: int = 16, seed: int = 0) -> None:
        super().__init__()
        _validation.integer(n_keys, "n_keys", minimum=2)
        _validation.integer(n_values, "n_values", minimum=2)
        _validation.integer(dim, "dim", minimum=1)
        rng = as_rng(seed)
        self.n_documents, self.n_values = n_keys**2, n_values
        first, second = np.divmod(np.arange(n_keys**2), n_keys)
        self.keys = np.stack([first, n_keys + second], axis=1)
        self.query_words = neural.Embedding(2 * n_keys, dim, rng=rng, std=0.3)
        self.article_words = neural.Embedding(2 * n_keys, dim, rng=rng, std=0.3)
        self.value_words = neural.Embedding(n_values, dim, rng=rng, std=0.3)
        self.reader = neural.Linear(dim, n_values, rng=rng)

    def log_prior(self, queries: IntArray) -> Tensor:
        """Log-probability of retrieving each article.

        Parameters
        ----------
        queries : numpy.ndarray
            Shape ``(B,)``; query ``i`` asks about the key of article ``i``.

        Returns
        -------
        Tensor
            Shape ``(B, D)``.
        """
        q = neural.sum(self.query_words(self.keys[queries]), axis=1)
        d = neural.sum(self.article_words(self.keys), axis=1)
        return neural.log_softmax(q @ neural.transpose(d))

    def log_likelihood(self, values: IntArray) -> Tensor:
        """Log-probability of each answer after reading each article.

        Parameters
        ----------
        values : numpy.ndarray
            The value stated by each article, shape ``(D,)``.

        Returns
        -------
        Tensor
            Shape ``(D, n_values)``.
        """
        return neural.log_softmax(self.reader(self.value_words(values)))

    def forward(self, queries: IntArray, values: IntArray) -> Tensor:
        """Log-probability of each answer, summed over the articles.

        Parameters
        ----------
        queries : numpy.ndarray
            Shape ``(B,)``.
        values : numpy.ndarray
            The value stated by each article, shape ``(D,)``.

        Returns
        -------
        Tensor
            Shape ``(B, n_values)``.
        """
        prior = self.log_prior(queries).reshape(len(queries), self.n_documents, 1)
        return neural.logsumexp(prior + self.log_likelihood(values), axis=1)

    def recall(self, queries: IntArray) -> float:
        """Fraction of queries whose own article is the first one retrieved.

        Parameters
        ----------
        queries : numpy.ndarray
            Shape ``(B,)``.

        Returns
        -------
        float
            Recall at 1; guessing gives one over the number of articles.
        """
        with neural.no_grad():
            top = self.log_prior(queries).data.argmax(axis=1)
        return float(np.mean(top == queries))


def train_realm(
    model: RealmModel,
    queries: IntArray,
    steps: int = 600,
    editions: bool = True,
    batch: int = 32,
    lr: float = 1e-2,
    seed: int = 0,
) -> neural.TrainResult:
    """Train retriever and reader together, from answers only.

    With ``editions``, every step uses a new edition of the encyclopedia, with the same keys
    and new values, so the only lasting way to be right is to find the right article. With a
    single edition, any article that happens to state the right value does as well, and the
    retriever may settle on one of those.

    Parameters
    ----------
    model : RealmModel
        The model, trained in place.
    queries : numpy.ndarray
        Queries to train on, shape ``(N,)``.
    steps : int, default 600
        Optimisation steps.
    editions : bool, default True
        Whether the values are drawn anew at each step.
    batch : int, default 32
        Queries per step.
    lr : float, default 1e-2
        Learning rate of Adam.
    seed : int, default 0
        Seed of the values and the batches.

    Returns
    -------
    TrainResult
        The loss history.

    Examples
    --------
    >>> m = RealmModel(n_keys=4)
    >>> _ = train_realm(m, np.arange(16), steps=300)
    >>> m.recall(np.arange(16))
    1.0
    """
    _validation.integer(batch, "batch", minimum=1)
    queries = np.asarray(queries)
    fixed: IntArray = as_rng(seed).integers(0, model.n_values, model.n_documents)

    def batches(rng: np.random.Generator) -> tuple[IntArray, IntArray]:
        values = rng.integers(0, model.n_values, model.n_documents) if editions else fixed
        return queries[rng.integers(0, len(queries), batch)], values

    def loss(m: neural.Module, data: tuple[IntArray, IntArray]) -> Tensor:
        q, values = data
        out: Tensor = -neural.mean(m(q, values)[np.arange(len(q)), values[q]])
        return out

    opt = neural.Adam(model.parameters(), lr=lr)
    result = neural.train(model, batches, loss, opt, steps, seed=seed, log_every=50)
    model.eval()
    return result
