"""Recurrent networks on the :mod:`generativeaikit.neural` engine: Elman, LSTM and GRU models and
seq2seq.

Every model reads one-hot tokens, so row ``x_t`` of the input weights is the embedding
of token ``x_t``, as in Elman (1990) and Mikolov et al. (2010).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit import neural as nn

__all__ = ["KINDS", "ElmanCell", "RecurrentNet", "Seq2Seq", "sequence_loss"]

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
        """Advance ``h`` (zeros by default) by one input ``x`` of shape ``(B, in)``."""
        if h is None:
            h = nn.Tensor(np.zeros((x.shape[0], self.hidden_size)))
        return nn.tanh(x @ self.weight_x + h @ self.weight_h + self.bias)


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
    if isinstance(cell, nn.LSTMCell):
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
        """``(B, T, n_out)`` logits for ``(B, T)`` tokens; ``retain`` keeps state gradients."""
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
        """``(B, T, H)`` hidden states of the last forward pass."""
        return np.stack([h.data for h in self.states], axis=1)


def sequence_loss(
    logits: nn.Tensor, targets: IntArray, mask: npt.NDArray[np.bool_] | None = None
) -> nn.Tensor:
    """Mean cross-entropy over the positions where ``mask`` is true (all by default).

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
    reverse_source
        Feed the source backwards, so its first token sits next to the first output.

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
        """The encoder's final state for ``(B, S)`` source tokens."""
        ids = _tokens(src, self.vocab_size)
        if self.reverse_source:
            ids = ids[:, ::-1]
        eye = np.eye(self.vocab_size)
        state: Any = None
        for t in range(ids.shape[1]):
            _, state = _step(self.encoder, nn.Tensor(eye[ids[:, t]]), state)
        return state

    def forward(self, src: IntArray, tgt: IntArray) -> nn.Tensor:
        """``(B, T, V)`` teacher-forced logits for ``(B, T)`` targets."""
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
        """Mean teacher-forced cross-entropy."""
        return sequence_loss(self(src, tgt), tgt)

    def translate(self, src: IntArray, length: int) -> IntArray:
        """Greedy decoding of ``length`` tokens."""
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
