"""Pointer networks: an attention distribution used as the output (Vinyals et al. 2015)."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.attention.systems.classic import AdditiveAttention
from generativeaikit.attention.utils.heads import Rng, as_generator
from generativeaikit.constants import DEFAULT_SEED

__all__ = ["PointerNetwork"]


class PointerNetwork(nn.Module):
    """A GRU encoder-decoder whose output is a position of its own input.

    The decoder scores every encoder state with additive attention and the softmax of those
    scores *is* the prediction, so the output vocabulary is as long as the input and one
    set of weights serves every length. An item already pointed at is masked, so the output
    is always a permutation of the input.

    Parameters
    ----------
    d_in : int
        The number of features of an input item.
    hidden : int
        The width of the encoder, the decoder and the scoring layer.
    rng : numpy.random.Generator or int
        The generator, or the seed, of the initial weights.

    References
    ----------
    O. Vinyals, M. Fortunato and N. Jaitly, "Pointer networks", *NeurIPS*, 2015.

    Examples
    --------
    >>> import numpy as np
    >>> net = PointerNetwork(1, 8, rng=0)
    >>> order = net.decode(np.random.default_rng(0).random((2, 5, 1)))
    >>> np.sort(order, axis=1).tolist()
    [[0, 1, 2, 3, 4], [0, 1, 2, 3, 4]]
    """

    def __init__(self, d_in: int, hidden: int, rng: Rng = DEFAULT_SEED) -> None:
        super().__init__()
        _validation.integer(d_in, "d_in", minimum=1)
        _validation.integer(hidden, "hidden", minimum=1)
        gen = as_generator(rng)
        self.embed = nn.Linear(d_in, hidden, rng=gen)
        self.encoder = nn.GRUCell(hidden, hidden, rng=gen)
        self.decoder = nn.GRUCell(hidden, hidden, rng=gen)
        self.attn = AdditiveAttention(hidden, hidden, hidden, rng=gen)

    def _run(
        self, x: npt.ArrayLike, order: npt.NDArray[np.int64] | None
    ) -> tuple[nn.Tensor, npt.NDArray[np.int64]]:
        items = np.asarray(x, dtype=float)
        _validation.array(items, "x", ndim=3)
        B, S, _ = items.shape
        e = self.embed(nn.Tensor(items))
        h, states = None, []
        for t in range(S):
            h = self.encoder(e[:, t], h)
            states.append(h)
        keys = nn.stack(states, axis=1)
        rows = np.arange(B)
        used = np.zeros((B, S), dtype=bool)
        y = nn.Tensor(np.zeros((B, e.shape[-1])))
        probs, picks = [], []
        for t in range(S):
            h = self.decoder(y, h)
            _, w = self.attn(h, keys, used.copy())
            pick: npt.NDArray[np.int64] = (
                w.data.argmax(-1).astype(np.int64) if order is None else order[:, t]
            )
            probs.append(w)
            picks.append(pick)
            used[rows, pick] = True
            y = e[rows, pick]
        return nn.stack(probs, axis=1), np.stack(picks, axis=1)

    def forward(self, x: npt.ArrayLike, order: npt.ArrayLike) -> nn.Tensor:
        """The pointer distributions when the correct items are fed back.

        Parameters
        ----------
        x : array_like
            ``(B, S, d_in)`` input items.
        order : array_like
            ``(B, S)`` target positions, a permutation of ``0 .. S - 1`` per row.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(B, S, S)`` probabilities: entry ``(b, t, j)`` is the chance that output
            ``t`` points at input ``j``.
        """
        return self._run(x, np.asarray(order, dtype=np.int64))[0]

    def loss(self, x: npt.ArrayLike, order: npt.ArrayLike) -> nn.Tensor:
        """The mean negative log-probability of the target positions.

        Parameters
        ----------
        x : array_like
            ``(B, S, d_in)`` input items.
        order : array_like
            ``(B, S)`` target positions.

        Returns
        -------
        generativeaikit.neural.Tensor
            The scalar loss.
        """
        t = np.asarray(order, dtype=np.int64)
        p = self(x, t)
        B, S = t.shape
        picked = p[np.arange(B)[:, None], np.arange(S)[None, :], t]
        return -nn.log(picked + 1e-12).mean()

    def decode(self, x: npt.ArrayLike) -> npt.NDArray[np.int64]:
        """Point greedily, feeding each choice back.

        Parameters
        ----------
        x : array_like
            ``(B, S, d_in)`` input items, of any length ``S``.

        Returns
        -------
        numpy.ndarray
            ``(B, S)`` positions, a permutation of ``0 .. S - 1`` per row.
        """
        with nn.no_grad():
            return self._run(x, None)[1]
