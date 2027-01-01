"""Recurrent networks on the :mod:`generativeaikit.neural` engine: Elman, LSTM and GRU models,
bidirectional networks and seq2seq.

Every model but :class:`CellNet` reads one-hot tokens, so row ``x_t`` of the input weights is
the embedding of token ``x_t``, as in Elman (1990) and Mikolov et al. (2010).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit import neural as nn

__all__ = [
    "KINDS",
    "BidirectionalNet",
    "CellNet",
    "ElmanCell",
    "IdentityCell",
    "NoForgetCell",
    "RecurrentNet",
    "Seq2Seq",
    "sequence_loss",
]

KINDS: tuple[str, ...] = ("elman", "lstm", "gru")
"""Names of the recurrent cells, a plain tanh cell, the LSTM and the GRU."""

IntArray = npt.NDArray[np.int64]


class ElmanCell(nn.Module):
    """A simple recurrent cell :math:`h_t = \\tanh(x_t W_x + h_{t-1} W_h + b)` (Elman, 1990).

    Parameters
    ----------
    input_size
        Width of each input vector.
    hidden_size
        Width of the hidden state.
    rng : int or numpy.random.Generator
        Seed or generator for the Xavier-uniform weights.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> ElmanCell(3, 4, rng=0)(nn.Tensor(np.ones((2, 3)))).shape
    (2, 4)
    """

    def __init__(
        self, input_size: int, hidden_size: int, rng: np.random.Generator | int = 0
    ) -> None:
        super().__init__()
        _validation.integer(input_size, "input_size", 1)
        _validation.integer(hidden_size, "hidden_size", 1)
        gen = np.random.default_rng(rng) if isinstance(rng, int) else rng
        self.hidden_size = hidden_size
        self.weight_x = nn.Tensor(
            nn.xavier_uniform((input_size, hidden_size), gen), requires_grad=True
        )
        self.weight_h = nn.Tensor(
            nn.xavier_uniform((hidden_size, hidden_size), gen), requires_grad=True
        )
        self.bias = nn.Tensor(np.zeros(hidden_size), requires_grad=True)

    def forward(self, x: nn.Tensor, h: nn.Tensor | None = None) -> nn.Tensor:
        """Advance the hidden state by one input.

        Parameters
        ----------
        x
            ``(B, input_size)`` input vectors.
        h
            ``(B, hidden_size)`` previous state; zeros when omitted.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(B, hidden_size)`` new state.
        """
        if h is None:
            h = nn.Tensor(np.zeros((x.shape[0], self.hidden_size)))
        return nn.tanh(x @ self.weight_x + h @ self.weight_h + self.bias)


class IdentityCell(nn.Module):
    """A ReLU cell whose recurrent weights start as the identity (Le, Jaitly and Hinton, 2015).

    :math:`h_t = \\mathrm{relu}(x_t W_x + h_{t-1} W_h + b)` with :math:`W_h = I` and
    :math:`b = 0`: before any training the state is copied from step to step and gradients
    neither vanish nor explode. Known as the IRNN.

    Parameters
    ----------
    input_size
        Width of each input vector.
    hidden_size
        Width of the hidden state.
    rng : int or numpy.random.Generator
        Seed or generator for the Gaussian input weights.
    scale
        Standard deviation of the input weights.

    References
    ----------
    Q. V. Le, N. Jaitly and G. E. Hinton, "A simple way to initialize recurrent networks of
    rectified linear units", arXiv:1504.00941 (2015).

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> h = nn.Tensor(np.array([[1.0, 2.0]]))
    >>> IdentityCell(3, 2)(nn.Tensor(np.zeros((1, 3))), h).data.tolist()
    [[1.0, 2.0]]
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        rng: np.random.Generator | int = 0,
        scale: float = 0.03,
    ) -> None:
        super().__init__()
        _validation.integer(input_size, "input_size", 1)
        _validation.integer(hidden_size, "hidden_size", 1)
        _validation.positive(scale, "scale")
        gen = np.random.default_rng(rng) if isinstance(rng, int) else rng
        self.hidden_size = hidden_size
        self.weight_x = nn.Tensor(
            gen.normal(0.0, scale, size=(input_size, hidden_size)), requires_grad=True
        )
        self.weight_h = nn.Tensor(np.eye(hidden_size), requires_grad=True)
        self.bias = nn.Tensor(np.zeros(hidden_size), requires_grad=True)

    def forward(self, x: nn.Tensor, h: nn.Tensor | None = None) -> nn.Tensor:
        """Advance the hidden state by one input.

        Parameters
        ----------
        x
            ``(B, input_size)`` input vectors.
        h
            ``(B, hidden_size)`` previous state; zeros when omitted.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(B, hidden_size)`` new state.
        """
        if h is None:
            h = nn.Tensor(np.zeros((x.shape[0], self.hidden_size)))
        return nn.relu(x @ self.weight_x + h @ self.weight_h + self.bias)


class NoForgetCell(nn.Module):
    """The LSTM cell as published in 1997, before the forget gate.

    :math:`c_t = c_{t-1} + i_t \\odot g_t` and :math:`h_t = o_t \\odot \\tanh(c_t)`. The
    memory :math:`c` can only be added to, so it drifts on a stream without resets. Gers,
    Schmidhuber and Cummins (2000) multiplied :math:`c_{t-1}` by a learned gate, which gives
    :class:`~generativeaikit.neural.LSTMCell`.

    Parameters
    ----------
    input_size
        Width of each input vector.
    hidden_size
        Width of the state and of the memory.
    rng : int or numpy.random.Generator
        Seed or generator for the Xavier-uniform weights.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> h, c = NoForgetCell(3, 4)(nn.Tensor(np.ones((2, 3))))
    >>> h.shape, c.shape
    ((2, 4), (2, 4))
    """

    def __init__(
        self, input_size: int, hidden_size: int, rng: np.random.Generator | int = 0
    ) -> None:
        super().__init__()
        _validation.integer(input_size, "input_size", 1)
        _validation.integer(hidden_size, "hidden_size", 1)
        gen = np.random.default_rng(rng) if isinstance(rng, int) else rng
        self.hidden_size = hidden_size
        self.weight_x = nn.Tensor(
            np.hstack([nn.xavier_uniform((input_size, hidden_size), gen) for _ in range(3)]),
            requires_grad=True,
        )
        self.weight_h = nn.Tensor(
            np.hstack([nn.xavier_uniform((hidden_size, hidden_size), gen) for _ in range(3)]),
            requires_grad=True,
        )
        self.bias = nn.Tensor(np.zeros(3 * hidden_size), requires_grad=True)

    def forward(
        self, x: nn.Tensor, state: tuple[nn.Tensor, nn.Tensor] | None = None
    ) -> tuple[nn.Tensor, nn.Tensor]:
        """Advance the state and the memory by one input.

        Parameters
        ----------
        x
            ``(B, input_size)`` input vectors.
        state
            Previous ``(h, c)``, each ``(B, hidden_size)``; zeros when omitted.

        Returns
        -------
        tuple of generativeaikit.neural.Tensor
            The new ``(h, c)``.
        """
        H = self.hidden_size
        if state is None:
            zeros = nn.Tensor(np.zeros((x.shape[0], H)))
            state = (zeros, zeros)
        h, c = state
        z = x @ self.weight_x + h @ self.weight_h + self.bias
        c = c + nn.sigmoid(z[:, :H]) * nn.tanh(z[:, H : 2 * H])
        return nn.sigmoid(z[:, 2 * H :]) * nn.tanh(c), c


def _cell(kind: str, n_in: int, hidden: int, rng: np.random.Generator) -> nn.Module:
    if kind == "elman":
        return ElmanCell(n_in, hidden, rng)
    if kind == "lstm":
        return nn.LSTMCell(n_in, hidden, rng)
    if kind == "gru":
        return nn.GRUCell(n_in, hidden, rng)
    raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")


def _step(cell: nn.Module, x: nn.Tensor, state: Any) -> tuple[nn.Tensor, Any]:
    """One step; returns the hidden output and the full state (``(h, c)`` for an LSTM)."""
    if isinstance(cell, nn.LSTMCell | NoForgetCell):
        h, c = cell(x, state)
        return h, (h, c)
    h = cell(x, state)
    return h, h


def _tokens(tokens: object, vocab: int) -> IntArray:
    arr = np.asarray(tokens)
    if arr.ndim != 2 or arr.dtype.kind not in "iu":
        raise ValueError("tokens must be a 2D integer array of shape (B, T)")
    if arr.size and (arr.min() < 0 or arr.max() >= vocab):
        raise ValueError(f"token ids must lie in [0, {vocab})")
    return arr.astype(np.int64)


class RecurrentNet(nn.Module):
    """A one-layer recurrent network with a linear readout at every step.

    Parameters
    ----------
    vocab_size
        Number of input token ids.
    hidden_size
        State width.
    kind
        ``"elman"``, ``"lstm"`` or ``"gru"``.
    n_out
        Output classes; defaults to ``vocab_size`` (a language model).
    seed
        Initialization seed.

    Attributes
    ----------
    states : list of generativeaikit.neural.Tensor
        The hidden-state tensors of the last forward pass, one ``(B, H)`` per step.

    Examples
    --------
    >>> import numpy as np
    >>> RecurrentNet(5, 8, "gru")(np.zeros((2, 3), dtype=np.int64)).shape
    (2, 3, 5)
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        kind: str = "lstm",
        n_out: int | None = None,
        seed: int = 0,
    ) -> None:
        super().__init__()
        _validation.integer(vocab_size, "vocab_size", 1)
        _validation.seed(seed)
        rng = np.random.default_rng(seed)
        self.vocab_size = vocab_size
        self.kind = kind
        self.cell = _cell(kind, vocab_size, hidden_size, rng)
        self.readout = nn.Linear(hidden_size, n_out or vocab_size, rng=rng)
        self.states: list[nn.Tensor] = []

    def forward(self, tokens: IntArray, retain: bool = False) -> nn.Tensor:
        """Read the tokens from a zero state and return the logits at every step.

        Parameters
        ----------
        tokens
            ``(B, T)`` token ids in ``[0, vocab_size)``.
        retain
            Keep the gradient of every hidden state in the backward pass, as
            :func:`~generativeaikit.recurrent.state_gradient_flow` needs.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(B, T, n_out)`` logits.
        """
        ids = _tokens(tokens, self.vocab_size)
        eye = np.eye(self.vocab_size)
        state: Any = None
        self.states = []
        for t in range(ids.shape[1]):
            h, state = _step(self.cell, nn.Tensor(eye[ids[:, t]]), state)
            if retain:
                h.retain_grad()
            self.states.append(h)
        logits: nn.Tensor = self.readout(nn.stack(self.states, axis=1))
        return logits

    @property
    def hidden_states(self) -> npt.NDArray[np.float64]:
        """The ``(B, T, H)`` hidden states of the last forward pass, as a plain array."""
        return np.stack([h.data for h in self.states], axis=1)


class CellNet(nn.Module):
    """Any recurrent cell run over real-valued inputs, with a linear readout at every step.

    Parameters
    ----------
    cell : generativeaikit.neural.Module
        An :class:`ElmanCell`, :class:`IdentityCell`, :class:`NoForgetCell`,
        :class:`~generativeaikit.neural.LSTMCell` or :class:`~generativeaikit.neural.GRUCell`.
    n_out
        Width of the output.
    seed
        Seed of the readout weights.

    Attributes
    ----------
    memory : numpy.ndarray
        ``(B, T, H)`` memory after every step of the last forward pass: the cell state ``c``
        of an LSTM, the hidden state otherwise.

    Examples
    --------
    >>> import numpy as np
    >>> net = CellNet(ElmanCell(2, 8), n_out=1)
    >>> net(np.zeros((3, 5, 2))).shape, net.memory.shape
    ((3, 5, 1), (3, 5, 8))
    """

    def __init__(self, cell: Any, n_out: int, seed: int = 0) -> None:
        super().__init__()
        _validation.integer(n_out, "n_out", 1)
        _validation.seed(seed)
        self.cell = cell
        hidden: int = cell.hidden_size
        self.readout = nn.Linear(hidden, n_out, rng=np.random.default_rng(seed))
        self.memory: npt.NDArray[np.float64] = np.empty((0, 0, hidden))

    def forward(self, inputs: npt.NDArray[np.float64]) -> nn.Tensor:
        """Read the inputs from a zero state and return the output at every step.

        Parameters
        ----------
        inputs
            ``(B, T, input_size)`` input vectors.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(B, T, n_out)`` outputs.
        """
        x = np.asarray(inputs, dtype=np.float64)
        if x.ndim != 3 or x.shape[1] == 0:
            raise ValueError("inputs must have shape (B, T, input_size) with T >= 1")
        state: Any = None
        hs, memory = [], []
        for t in range(x.shape[1]):
            h, state = _step(self.cell, nn.Tensor(x[:, t]), state)
            hs.append(h)
            memory.append(state[1].data if isinstance(state, tuple) else state.data)
        self.memory = np.stack(memory, axis=1)
        out: nn.Tensor = self.readout(nn.stack(hs, axis=1))
        return out


class BidirectionalNet(nn.Module):
    """Two recurrent networks, one per direction, read together (Schuster and Paliwal, 1997).

    One state reads the sequence from the left and another from the right. The output at
    step ``t`` is a linear function of both, so it depends on the whole sequence.

    Parameters
    ----------
    vocab_size
        Number of input token ids.
    hidden_size
        Width of each of the two states.
    kind
        ``"elman"``, ``"lstm"`` or ``"gru"``.
    n_out
        Output classes; defaults to ``vocab_size``.
    seed
        Initialization seed.

    References
    ----------
    M. Schuster and K. K. Paliwal, "Bidirectional recurrent neural networks", *IEEE
    Transactions on Signal Processing* 45(11), 2673-2681 (1997).

    Examples
    --------
    >>> import numpy as np
    >>> BidirectionalNet(5, 8, n_out=2)(np.zeros((2, 3), dtype=np.int64)).shape
    (2, 3, 2)
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        kind: str = "lstm",
        n_out: int | None = None,
        seed: int = 0,
    ) -> None:
        super().__init__()
        _validation.integer(vocab_size, "vocab_size", 1)
        _validation.seed(seed)
        rng = np.random.default_rng(seed)
        self.vocab_size = vocab_size
        self.forward_cell = _cell(kind, vocab_size, hidden_size, rng)
        self.backward_cell = _cell(kind, vocab_size, hidden_size, rng)
        self.readout = nn.Linear(2 * hidden_size, n_out or vocab_size, rng=rng)

    def forward(self, tokens: IntArray) -> nn.Tensor:
        """Read the tokens in both directions and return the logits at every step.

        Parameters
        ----------
        tokens
            ``(B, T)`` token ids in ``[0, vocab_size)``.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(B, T, n_out)`` logits.
        """
        ids = _tokens(tokens, self.vocab_size)
        eye = np.eye(self.vocab_size)
        T = ids.shape[1]
        left: list[nn.Tensor] = []
        right: list[nn.Tensor] = []
        state: Any = None
        for t in range(T):
            h, state = _step(self.forward_cell, nn.Tensor(eye[ids[:, t]]), state)
            left.append(h)
        state = None
        for t in reversed(range(T)):
            h, state = _step(self.backward_cell, nn.Tensor(eye[ids[:, t]]), state)
            right.append(h)
        both = nn.concat([nn.stack(left, axis=1), nn.stack(right[::-1], axis=1)], axis=2)
        logits: nn.Tensor = self.readout(both)
        return logits


def sequence_loss(
    logits: nn.Tensor, targets: IntArray, mask: npt.NDArray[np.bool_] | None = None
) -> nn.Tensor:
    """Mean cross-entropy over the positions where ``mask`` is true.

    Parameters
    ----------
    logits
        ``(B, T, V)`` scores.
    targets
        ``(B, T)`` class ids in ``[0, V)``.
    mask
        ``(B, T)`` booleans, true where the loss counts; every position when omitted.

    Returns
    -------
    generativeaikit.neural.Tensor
        Scalar loss in nats per counted position.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> y = np.array([[1, 0]])
    >>> loss = sequence_loss(nn.Tensor(np.zeros((1, 2, 4))), y, np.array([[True, False]]))
    >>> bool(abs(loss.item() - np.log(4)) < 1e-12)
    True
    """
    t = np.asarray(targets, dtype=np.int64)
    if mask is not None:
        t = np.where(mask, t, -1)
    return nn.cross_entropy(logits, t, ignore_index=-1)


class Seq2Seq(nn.Module):
    """An encoder-decoder RNN whose encoder state starts the decoder (Sutskever et al., 2014).

    The decoder reads ``BOS`` (id ``vocab_size``) and then the previous target token
    (teacher forcing) and predicts the next one.

    Parameters
    ----------
    vocab_size
        Number of token ids, shared by the source and the target.
    hidden_size
        State width of the encoder and the decoder.
    kind
        ``"elman"``, ``"lstm"`` or ``"gru"``.
    reverse_source
        Feed the source backwards, so its first token sits next to the first output.
    seed
        Initialization seed.

    Examples
    --------
    >>> import numpy as np
    >>> m = Seq2Seq(4, 8)
    >>> m.translate(np.zeros((2, 3), dtype=np.int64), length=5).shape
    (2, 5)
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        kind: str = "lstm",
        reverse_source: bool = False,
        seed: int = 0,
    ) -> None:
        super().__init__()
        _validation.integer(vocab_size, "vocab_size", 1)
        _validation.seed(seed)
        rng = np.random.default_rng(seed)
        self.vocab_size = vocab_size
        self.reverse_source = reverse_source
        self.encoder = _cell(kind, vocab_size, hidden_size, rng)
        self.decoder = _cell(kind, vocab_size + 1, hidden_size, rng)
        self.readout = nn.Linear(hidden_size, vocab_size, rng=rng)

    def encode(self, src: IntArray) -> Any:
        """Read the source, backwards if ``reverse_source``, and return the encoder's final state.

        Parameters
        ----------
        src
            ``(B, S)`` source token ids in ``[0, vocab_size)``.

        Returns
        -------
        generativeaikit.neural.Tensor or tuple
            ``(B, hidden_size)`` state, or the pair ``(h, c)`` of them for an LSTM.
        """
        ids = _tokens(src, self.vocab_size)
        if self.reverse_source:
            ids = ids[:, ::-1]
        eye = np.eye(self.vocab_size)
        state: Any = None
        for t in range(ids.shape[1]):
            _, state = _step(self.encoder, nn.Tensor(eye[ids[:, t]]), state)
        return state

    def forward(self, src: IntArray, tgt: IntArray) -> nn.Tensor:
        """Score the target with teacher forcing.

        Parameters
        ----------
        src
            ``(B, S)`` source token ids in ``[0, vocab_size)``.
        tgt
            ``(B, T)`` target token ids in ``[0, vocab_size)``.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(B, T, vocab_size)`` logits; step ``t`` has seen the targets before ``t``.
        """
        y = _tokens(tgt, self.vocab_size)
        state = self.encode(src)
        eye = np.eye(self.vocab_size + 1)
        prev = np.concatenate([np.full((y.shape[0], 1), self.vocab_size), y[:, :-1]], axis=1)
        outs = []
        for t in range(y.shape[1]):
            h, state = _step(self.decoder, nn.Tensor(eye[prev[:, t]]), state)
            outs.append(h)
        logits: nn.Tensor = self.readout(nn.stack(outs, axis=1))
        return logits

    def loss(self, src: IntArray, tgt: IntArray) -> nn.Tensor:
        """Mean cross-entropy of the target tokens under teacher forcing.

        Parameters
        ----------
        src
            ``(B, S)`` source token ids in ``[0, vocab_size)``.
        tgt
            ``(B, T)`` target token ids in ``[0, vocab_size)``.

        Returns
        -------
        generativeaikit.neural.Tensor
            Scalar loss in nats per target token.
        """
        return sequence_loss(self(src, tgt), tgt)

    def translate(self, src: IntArray, length: int) -> IntArray:
        """Decode greedily, feeding each most likely token back to the decoder.

        Parameters
        ----------
        src
            ``(B, S)`` source token ids in ``[0, vocab_size)``.
        length
            Number of tokens to generate; there is no end-of-sequence token.

        Returns
        -------
        numpy.ndarray
            ``(B, length)`` token ids.
        """
        _validation.integer(length, "length", 1)
        eye = np.eye(self.vocab_size + 1)
        with nn.no_grad():
            state = self.encode(src)
            prev = np.full(np.asarray(src).shape[0], self.vocab_size)
            out = np.empty((prev.shape[0], length), dtype=np.int64)
            for t in range(length):
                h, state = _step(self.decoder, nn.Tensor(eye[prev]), state)
                prev = np.argmax(self.readout(h).data, axis=1)
                out[:, t] = prev
        return out
