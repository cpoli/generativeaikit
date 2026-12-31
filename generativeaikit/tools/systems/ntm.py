r"""Neural Turing machine: a network that learns to read and write an external memory.

A controller emits, for each head, a key :math:`k`, a key strength :math:`\beta`, a gate
:math:`g`, a shift distribution :math:`s` and a sharpening exponent :math:`\gamma`. They turn
the head's last weights into the next ones, by content first and then by location:

.. math::

   w^c = \operatorname{softmax}(\beta \cos(k, M_i)), \quad
   w^g = g\, w^c + (1 - g)\, w_{t-1}, \quad
   \tilde w = w^g * s, \quad
   w_i = \frac{\tilde w_i^{\gamma}}{\sum_j \tilde w_j^{\gamma}} .

The write head then erases and adds, :math:`M_i \leftarrow M_i (1 - w_i e) + w_i a`, and the
read head returns :math:`\sum_i w_i M_i`. Every step is differentiable, so the program that
moves the heads is learned from examples of input and output alone.

References
----------
A. Graves, G. Wayne and I. Danihelka, "Neural Turing machines", arXiv:1410.5401, 2014.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation, neural
from generativeaikit.neural import Tensor
from generativeaikit.tools.core.base import FloatArray, NTMTrace
from generativeaikit.tools.utils import as_rng

__all__ = [
    "LSTMCopier",
    "NeuralTuringMachine",
    "copy_accuracy",
    "copy_sequences",
    "train_copy",
]


def copy_sequences(
    n: int, length: int, bits: int = 4, seed: int | np.random.Generator = 0
) -> tuple[FloatArray, FloatArray]:
    """The copy task: see a sequence of random bit vectors, then write it out from memory.

    The input is a start flag, the sequence, a stop flag and then ``length`` blank steps,
    during which the sequence has to be produced.

    Parameters
    ----------
    n : int
        Number of sequences, at least 1.
    length : int
        Vectors per sequence, at least 1.
    bits : int, default 4
        Bits per vector, at least 1.
    seed : int or numpy.random.Generator, default 0
        Seed of the bits.

    Returns
    -------
    inputs : numpy.ndarray
        Shape ``(n, 2 * length + 2, bits + 2)``; the last two channels are the flags.
    targets : numpy.ndarray
        The sequences, shape ``(n, length, bits)``.

    Examples
    --------
    >>> x, y = copy_sequences(1, 2, bits=3)
    >>> x[0, :4].astype(int).tolist()
    [[0, 0, 0, 1, 0], [1, 1, 1, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 1]]
    """
    _validation.integer(n, "n", minimum=1)
    _validation.integer(length, "length", minimum=1)
    _validation.integer(bits, "bits", minimum=1)
    y = as_rng(seed).integers(0, 2, (n, length, bits)).astype(np.float64)
    x = np.zeros((n, 2 * length + 2, bits + 2))
    x[:, 0, bits] = 1
    x[:, 1 : length + 1, :bits] = y
    x[:, length + 1, bits + 1] = 1
    return x, y


class NeuralTuringMachine(neural.Module):
    """A feed-forward controller with one read head and one write head.

    The controller has no recurrent state of its own: whatever the machine remembers is in
    the memory and in the position of its heads.

    Parameters
    ----------
    bits : int, default 4
        Bits per vector of the task.
    slots : int, default 16
        Rows of the memory; the shift wraps around.
    width : int, default 8
        Length of each row.
    hidden : int, default 32
        Units of the controller.
    seed : int, default 0
        Seed of the initial weights.

    Examples
    --------
    >>> m = NeuralTuringMachine()
    >>> m(copy_sequences(2, 3)[0]).shape, m.num_parameters() < 3000
    ((2, 8, 4), True)
    """

    def __init__(
        self, bits: int = 4, slots: int = 16, width: int = 8, hidden: int = 32, seed: int = 0
    ) -> None:
        super().__init__()
        for value, name in ((bits, "bits"), (width, "width"), (hidden, "hidden")):
            _validation.integer(value, name, minimum=1)
        _validation.integer(slots, "slots", minimum=3)
        rng = as_rng(seed)
        self.slots, self.width = slots, width
        self.controller = neural.Linear(bits + 2 + width, hidden, rng=rng)
        # Each head: key, strength, gate, 3 shifts, exponent. The write head adds erase, add.
        self.heads = neural.Linear(hidden, 2 * (width + 6) + 2 * width, rng=rng)
        self.output = neural.Linear(hidden + width, bits, rng=rng)

    def _address(self, p: Tensor, memory: Tensor, last: Tensor) -> Tensor:
        w = self.width
        key, strength = neural.tanh(p[:, :w]), neural.softplus(p[:, w : w + 1])
        gate, shift = neural.sigmoid(p[:, w + 1 : w + 2]), neural.softmax(p[:, w + 2 : w + 5])
        gamma = 1 + neural.softplus(p[:, w + 5 :])
        key = key / neural.pow(neural.sum(key * key, axis=-1, keepdims=True) + 1e-8, 0.5)
        norm = neural.pow(neural.sum(memory * memory, axis=-1, keepdims=True) + 1e-8, 0.5)
        cosine = neural.sum(memory / norm * key.reshape(-1, 1, w), axis=-1)
        content = neural.softmax(strength * cosine)
        gated = gate * content + (1 - gate) * last
        moved = Tensor(np.zeros(gated.shape))
        for i, step in enumerate((-1, 0, 1)):
            moved = (
                moved + shift[:, i : i + 1] * gated[:, (np.arange(self.slots) - step) % self.slots]
            )
        sharp = neural.exp(gamma * neural.log(moved + 1e-12))
        return sharp / neural.sum(sharp, axis=-1, keepdims=True)

    def _run(self, x: FloatArray) -> tuple[Tensor, FloatArray, FloatArray]:
        b, w = len(x), self.width
        start = np.zeros((b, self.slots))
        start[:, 0] = 1
        read = write = Tensor(start)
        memory = Tensor(np.full((b, self.slots, w), 1e-2))
        r = Tensor(np.zeros((b, w)))
        logits, reads, writes = [], [], []
        n = w + 6
        for t in range(x.shape[1]):
            h = neural.tanh(self.controller(neural.concat([Tensor(x[:, t]), r], axis=1)))
            p = self.heads(h)
            write = self._address(p[:, :n], memory, write)
            erase = neural.sigmoid(p[:, 2 * n : 2 * n + w]).reshape(b, 1, w)
            add = neural.tanh(p[:, 2 * n + w :]).reshape(b, 1, w)
            at = write.reshape(b, self.slots, 1)
            memory = memory * (1 - at * erase) + at * add
            read = self._address(p[:, n : 2 * n], memory, read)
            r = neural.sum(memory * read.reshape(b, self.slots, 1), axis=1)
            logits.append(self.output(neural.concat([h, r], axis=1)))
            reads.append(read.data)
            writes.append(write.data)
        return neural.stack(logits, axis=1), np.stack(reads, axis=1), np.stack(writes, axis=1)

    def forward(self, x: FloatArray) -> Tensor:
        """Run the machine over a batch of input sequences.

        Parameters
        ----------
        x : numpy.ndarray
            Inputs, shape ``(B, T, bits + 2)``.

        Returns
        -------
        Tensor
            Logits of the output bits, shape ``(B, T, bits)``.
        """
        return self._run(x)[0]

    def trace(self, x: FloatArray) -> NTMTrace:
        """Run the machine without gradients and record where its heads point.

        Parameters
        ----------
        x : numpy.ndarray
            Inputs, shape ``(B, T, bits + 2)``.

        Returns
        -------
        NTMTrace
            The logits and the weights of both heads at each step.
        """
        with neural.no_grad():
            logits, read, write = self._run(x)
        return NTMTrace(logits.data, read, write)


class LSTMCopier(neural.Module):
    """An LSTM for the copy task, whose only memory is its fixed-size state.

    Parameters
    ----------
    bits : int, default 4
        Bits per vector of the task.
    hidden : int, default 64
        Units of the LSTM.
    seed : int, default 0
        Seed of the initial weights.

    Examples
    --------
    >>> LSTMCopier()(copy_sequences(2, 3)[0]).shape
    (2, 8, 4)
    """

    def __init__(self, bits: int = 4, hidden: int = 64, seed: int = 0) -> None:
        super().__init__()
        rng = as_rng(seed)
        self.cell = neural.LSTMCell(bits + 2, hidden, rng=rng)
        self.output = neural.Linear(hidden, bits, rng=rng)

    def forward(self, x: FloatArray) -> Tensor:
        """Run the LSTM over a batch of input sequences.

        Parameters
        ----------
        x : numpy.ndarray
            Inputs, shape ``(B, T, bits + 2)``.

        Returns
        -------
        Tensor
            Logits of the output bits, shape ``(B, T, bits)``.
        """
        state, out = None, []
        for t in range(x.shape[1]):
            state = self.cell(Tensor(x[:, t]), state)
            out.append(self.output(state[0]))
        return neural.stack(out, axis=1)


def train_copy(
    model: NeuralTuringMachine | LSTMCopier,
    steps: int = 1500,
    max_length: int = 6,
    bits: int = 4,
    batch: int = 16,
    lr: float = 5e-3,
    seed: int = 0,
) -> neural.TrainResult:
    """Train ``model`` on the copy task with sequences of 1 to ``max_length`` vectors.

    The loss is the binary cross-entropy of the output bits, with gradients clipped to norm
    1. The defaults take about 11 seconds on an M4 for a :class:`NeuralTuringMachine`.

    Parameters
    ----------
    model : NeuralTuringMachine or LSTMCopier
        The network, trained in place.
    steps : int, default 1500
        Optimisation steps.
    max_length : int, default 6
        Longest training sequence, at least 1.
    bits : int, default 4
        Bits per vector, as in ``model``.
    batch : int, default 16
        Sequences per step.
    lr : float, default 5e-3
        Learning rate of Adam.
    seed : int, default 0
        Seed of the sequences.

    Returns
    -------
    TrainResult
        The loss history.
    """
    _validation.integer(max_length, "max_length", minimum=1)

    def batches(rng: np.random.Generator) -> tuple[FloatArray, FloatArray]:
        return copy_sequences(batch, int(rng.integers(1, max_length + 1)), bits, rng)

    def loss(m: neural.Module, data: tuple[FloatArray, FloatArray]) -> Tensor:
        x, y = data
        z = m(x)[:, -y.shape[1] :]
        out: Tensor = neural.mean(neural.softplus(z) - z * y)
        return out

    opt = neural.Adam(model.parameters(), lr=lr)
    result = neural.train(model, batches, loss, opt, steps, seed=seed, clip=1.0)
    model.eval()
    return result


def copy_accuracy(
    model: NeuralTuringMachine | LSTMCopier,
    length: int,
    bits: int = 4,
    n: int = 200,
    seed: int = 1,
) -> float:
    """Fraction of bits that ``model`` copies correctly from sequences of one length.

    Parameters
    ----------
    model : NeuralTuringMachine or LSTMCopier
        The network.
    length : int
        Vectors per sequence.
    bits : int, default 4
        Bits per vector, as in ``model``.
    n : int, default 200
        Number of sequences.
    seed : int, default 1
        Seed of the sequences.

    Returns
    -------
    float
        Accuracy; guessing gives 0.5.

    Examples
    --------
    >>> 0.3 < copy_accuracy(NeuralTuringMachine(), 4) < 0.7
    True
    """
    x, y = copy_sequences(n, length, bits, seed)
    with neural.no_grad():
        z = model(x).data[:, -length:]
    return float(np.mean((z > 0) == (y > 0.5)))
