Recurrent networks: breakthroughs
=================================

.. include:: /_generated/nav/recurrent.rst

.. epigraph::

   "Time is clearly important in cognition. It is inextricably bound up with many
   behaviors (such as language) which express themselves as temporal sequences."
   -- Jeffrey L. Elman, 1990

A recurrent network reads a sequence one token at a time and carries everything it
has seen in a fixed-size state. That state is a *memory*: Hopfield's 1982 network
stored patterns in a weight matrix, statistical physics worked out how many fit, and
the fast weights of 1992 wrote key-value pairs into a matrix by outer products. Elman
and Werbos turned the state into a learned representation trained by backpropagation
through time, Williams and Zipser computed the same gradient forwards, and Bengio,
Simard and Frasconi proved why it was so hard to train over long gaps.

The field found three ways around that result. The LSTM protects its cell with gates, to
which the forget gate was added in 2000. Echo state networks leave the recurrent weights
random and train only the readout. Identity and orthogonal weights preserve the length of
the gradient. The gates won: the LSTM, run in both directions where the whole input is
known, the GRU and the encoder-decoder made recurrent networks the standard sequence
model until the transformer replaced them in 2017.

The transformer's cost grows with the square of the sequence length and its cache
grows without bound. From 2020 the field came back to recurrence with a new
understanding: causal linear attention *is* an RNN whose state is the fast-weight
matrix, and a softmax read of a key-value memory *is* a modern Hopfield update, which
grew out of the dense associative memories of 2016.
The delta rule, retention, RWKV, structured and selective state spaces, DeltaNet,
Titans and exact flow linear attention are all ways of writing to and decaying that
matrix, and each one has a parallel form for training and a recurrent form for
inference that give the same numbers.

This chronology traces those ideas through :mod:`generativeaikit.recurrent`. Each entry gives
the method and its key equation and links the code and a gallery example that
reproduces it. The gated networks are trained with :mod:`generativeaikit.neural`. The linear
memories are plain NumPy, checked form against form, and compared with softmax
attention on the associative-recall and induction tasks of :mod:`generativeaikit.datasets`.

.. contents:: Timeline
   :local:
   :depth: 1

1982 -- Hopfield's associative memory
-------------------------------------

John Hopfield showed that a network of binary neurons with symmetric weights has an
energy that asynchronous updates never raise. Patterns stored by the Hebb rule are
local minima of that energy, so a corrupted cue rolls downhill to the nearest stored
pattern. About :math:`0.138N` random patterns fit in :math:`N` neurons, a number that the
theory of 1985 explains:

.. math::

   W = \frac1N \sum_\mu \xi^\mu \xi^{\mu\top} - \frac PN I, \qquad
   s_i \leftarrow \operatorname{sign}\Big(\sum_j W_{ij} s_j\Big), \qquad
   E = -\tfrac12 s^\top W s .

*Implementation:* :func:`generativeaikit.recurrent.systems.hopfield.hebbian`,
:func:`~generativeaikit.recurrent.systems.hopfield.hopfield_recall` and
:func:`~generativeaikit.recurrent.systems.hopfield.capacity_curve`.

*References:* J. J. Hopfield, "Neural networks and physical systems with emergent
collective computational abilities", *PNAS* 79(8), 2554–2558 (1982),
`DOI <https://doi.org/10.1073/pnas.79.8.2554>`__.

.. minigallery:: ../../examples/recurrent/memories/plot_01_hopfield.py

1985 -- The theory of Hopfield capacity
---------------------------------------

Daniel Amit, Hanoch Gutfreund and Haim Sompolinsky explained the capacity that Hopfield
had read off his simulations. They treated the network as a spin glass: the patterns that
are not being recalled act on each neuron as Gaussian noise, and recall at load
:math:`\alpha = P/N` needs a solution with :math:`y > 0` of

.. math::

   \sqrt{2\alpha} = \frac{\operatorname{erf}(y)}{y} - \frac{2}{\sqrt\pi}\, e^{-y^2},
   \qquad m = \operatorname{erf}(y),

where :math:`m` is the overlap with the stored pattern. There is none above
:math:`\alpha_c \approx 0.138`. The overlap just below it is still 0.97, so memory ends
with a jump and not by slow decay. The work brought statistical physics into the study of
neural networks.

*Implementation:* :func:`generativeaikit.recurrent.systems.hopfield.critical_load` and
:func:`~generativeaikit.recurrent.systems.hopfield.ags_overlap`, compared with simulated
networks of 100 and 400 neurons.

*References:* D. J. Amit, H. Gutfreund and H. Sompolinsky, "Storing infinite numbers of
patterns in a spin-glass model of neural networks", *Physical Review Letters* 55(14),
1530–1533 (1985), `DOI <https://doi.org/10.1103/PhysRevLett.55.1530>`__; D. J. Amit,
H. Gutfreund and H. Sompolinsky, "Statistical mechanics of neural networks near
saturation", *Annals of Physics* 173(1), 30–67 (1987),
`DOI <https://doi.org/10.1016/0003-4916(87)90092-3>`__.

.. minigallery:: ../../examples/recurrent/memories/plot_21_hopfield_theory.py

1989 -- Real-time recurrent learning
------------------------------------

Ronald Williams and David Zipser computed the gradient of a recurrent network forwards in
time. The network carries the sensitivity of its state to every weight and updates it
with each token, so it can learn while it runs and never stores the past:

.. math::

   S_t = \frac{\partial h_t}{\partial \theta}
       = \Big(S_{t-1} W_h + \frac{\partial^+ z_t}{\partial \theta}\Big)
         \operatorname{diag}(1 - h_t^2), \qquad
   \frac{\partial L_t}{\partial \theta} = S_t \frac{\partial L_t}{\partial h_t} .

The gradient is the same as that of backpropagation through time. The price is a
sensitivity of about :math:`H^3` numbers for :math:`H` units and :math:`H^4` operations
per step, which is why backpropagation won.

*Implementation:* :func:`generativeaikit.recurrent.systems.through_time.rtrl`, equal to
:func:`~generativeaikit.recurrent.systems.through_time.bptt` to rounding, and
:func:`~generativeaikit.recurrent.systems.through_time.train_rtrl`, which updates the weights
after every token.

*References:* R. J. Williams and D. Zipser, "A learning algorithm for continually running
fully recurrent neural networks", *Neural Computation* 1(2), 270–280 (1989),
`DOI <https://doi.org/10.1162/neco.1989.1.2.270>`__.

.. minigallery:: ../../examples/recurrent/simple_rnns/plot_23_rtrl.py

1990 -- Elman's simple recurrent network
----------------------------------------

Jeffrey Elman copied the hidden layer into "context units" that feed back as input
at the next step, so the network has to discover the structure of time for itself.
Trained to predict the next letter of a stream of words, its error rises at word
boundaries and falls inside words:

.. math::

   h_t = \tanh(W_x x_t + W_h h_{t-1} + b), \qquad \hat y_t = \operatorname{softmax}(W_y h_t).

*Implementation:* :class:`generativeaikit.recurrent.systems.rnn.ElmanCell` and
:class:`~generativeaikit.recurrent.systems.rnn.RecurrentNet`, trained with
:func:`~generativeaikit.recurrent.systems.rnn.sequence_loss`.

*References:* J. L. Elman, "Finding structure in time", *Cognitive Science* 14(2),
179–211 (1990), `DOI <https://doi.org/10.1207/s15516709cog1402_1>`__.

.. minigallery:: ../../examples/recurrent/simple_rnns/plot_02_elman.py

1990 -- Werbos's backpropagation through time
---------------------------------------------

Paul Werbos unrolled the recurrence into a deep feed-forward network with shared
weights and ran the chain rule backwards through it. The error at step :math:`t`
collects the local loss and the error passed back from step :math:`t+1`; truncating
that backward pass after :math:`k` steps trades exactness for memory:

.. math::

   g_t = \Big(\frac{\partial L_t}{\partial h_t} + g_{t+1} W_h^\top\Big) \odot (1 - h_t^2),
   \qquad \frac{\partial L}{\partial W_h} = \sum_t h_{t-1}^\top g_t .

*Implementation:* :func:`generativeaikit.recurrent.systems.through_time.bptt` writes the
gradients by hand, with an optional truncation, and
:func:`~generativeaikit.recurrent.systems.through_time.train_bptt` trains with them.

*References:* P. J. Werbos, "Backpropagation through time: what it does and how to
do it", *Proceedings of the IEEE* 78(10), 1550–1560 (1990),
`DOI <https://doi.org/10.1109/5.58337>`__.

.. minigallery:: ../../examples/recurrent/simple_rnns/plot_03_bptt.py

1992 -- Schmidhuber's fast weight programmers
---------------------------------------------

Jürgen Schmidhuber let one network program the weights of another: a slow network
emits a key and a value at every step, and their outer product is added to a fast
weight matrix that the next queries read. This is causal linear attention with no
normalization, 28 years early:

.. math::

   W_t = W_{t-1} + v_t k_t^\top, \qquad y_t = W_t q_t .

*Implementation:* :func:`generativeaikit.recurrent.systems.linear_attention.fast_weights`;
recall against softmax attention by
:func:`~generativeaikit.recurrent.systems.recall.recall_vs_pairs`.

*References:* J. Schmidhuber, "Learning to control fast-weight memories: an
alternative to dynamic recurrent networks", *Neural Computation* 4(1), 131–139
(1992), `DOI <https://doi.org/10.1162/neco.1992.4.1.131>`__.

.. minigallery:: ../../examples/recurrent/memories/plot_04_fast_weights.py

1994 -- Long-term dependencies are hard to learn
------------------------------------------------

Bengio, Simard and Frasconi proved that a recurrent network that stores a bit
robustly must have contracting dynamics, and then the gradient from a distant step
shrinks exponentially: the Jacobian product is bounded by the norm of :math:`W_h`
raised to the lag. (Hochreiter had found the same in his 1991 thesis.)

.. math::

   \Big\lVert \frac{\partial h_T}{\partial h_t} \Big\rVert
   = \Big\lVert \prod_{s=t+1}^{T} \operatorname{diag}(1 - h_s^2) W_h^\top \Big\rVert
   \le \lVert W_h \rVert^{T-t}.

*Implementation:* :func:`generativeaikit.recurrent.systems.gradient_flow.rnn_jacobian_flow`
and :func:`~generativeaikit.recurrent.systems.gradient_flow.state_gradient_flow`; the latch
task is :func:`generativeaikit.recurrent.utils.tasks.latch_task`.

*References:* Y. Bengio, P. Simard and P. Frasconi, "Learning long-term dependencies
with gradient descent is difficult", *IEEE Transactions on Neural Networks* 5(2),
157–166 (1994), `DOI <https://doi.org/10.1109/72.279181>`__.

.. minigallery:: ../../examples/recurrent/simple_rnns/plot_05_vanishing_gradients.py

1997 -- Long short-term memory
------------------------------

Hochreiter and Schmidhuber gave the unit a cell that changes only additively, behind
multiplicative input and output gates. The error flows back through the cell unchanged,
the "constant error carousel", and the network bridges gaps of hundreds of steps:

.. math::

   c_t = c_{t-1} + i_t \odot g_t, \qquad h_t = o_t \odot \tanh(c_t).

*Implementation:* :class:`generativeaikit.recurrent.systems.rnn.RecurrentNet` with
``kind="lstm"``, built on the LSTM cell of :mod:`generativeaikit.neural`. That cell has the
forget gate of 2000, so the example holds the gate near one with a bias of 5 to get the
carousel back. It solves a 50-step latch that the Elman network and the default LSTM
cannot.

*References:* S. Hochreiter and J. Schmidhuber, "Long short-term memory", *Neural
Computation* 9(8), 1735–1780 (1997),
`DOI <https://doi.org/10.1162/neco.1997.9.8.1735>`__.

.. minigallery:: ../../examples/recurrent/gated_rnns/plot_06_lstm.py

1997 -- Bidirectional recurrent networks
----------------------------------------

When the whole sequence is already there, as in transcribing a recording or tagging a
sentence, nothing forces a network to ignore what comes next. Mike Schuster and Kuldip
Paliwal ran one network from each end and read both states at every step:

.. math::

   \overrightarrow{h}_t = f(x_t, \overrightarrow{h}_{t-1}), \qquad
   \overleftarrow{h}_t = f(x_t, \overleftarrow{h}_{t+1}), \\
   \hat y_t = \operatorname{softmax}\big(
   [\overrightarrow{h}_t, \overleftarrow{h}_t]\, W_y + b\big).

Speech recognizers, taggers, the encoders of the first attention models and ELMo were
built this way, and BERT kept the principle without the recurrence.

*Implementation:* :class:`generativeaikit.recurrent.systems.rnn.BidirectionalNet`. On the task of
:func:`~generativeaikit.recurrent.utils.tasks.neighbour_sum` a network that only looks back
cannot get below a loss of :math:`\ln 2`, and the bidirectional one reaches zero.

*References:* M. Schuster and K. K. Paliwal, "Bidirectional recurrent neural networks",
*IEEE Transactions on Signal Processing* 45(11), 2673–2681 (1997),
`DOI <https://doi.org/10.1109/78.650093>`__.

.. minigallery:: ../../examples/recurrent/gated_rnns/plot_26_bidirectional.py

2000 -- The forget gate
-----------------------

A cell that can only add never forgets. On a continual stream, with no marked ends at
which to reset it, the 1997 cell grows until its output saturates. Felix Gers, Jürgen
Schmidhuber and Fred Cummins multiplied the old cell by a learned gate, so that the
network can empty its own memory:

.. math::

   c_t = f_t \odot c_{t-1} + i_t \odot g_t, \qquad
   f_t = \sigma(x_t W_{xf} + h_{t-1} W_{hf} + b_f) .

This is the cell that is now simply called the LSTM, and the GRU, Mamba and gated DeltaNet
all decide in the same way how much of the old state to keep.

*Implementation:* :class:`generativeaikit.recurrent.systems.rnn.NoForgetCell` is the cell of
1997, trained inside :class:`~generativeaikit.recurrent.systems.rnn.CellNet` against the LSTM cell
of :mod:`generativeaikit.neural`. On streams twenty times longer than in training its accuracy
falls to chance, while the cell with a forget gate stays above 95%.

*References:* F. A. Gers, J. Schmidhuber and F. Cummins, "Learning to forget: continual
prediction with LSTM", *Neural Computation* 12(10), 2451–2471 (2000),
`DOI <https://doi.org/10.1162/089976600300015015>`__.

.. minigallery:: ../../examples/recurrent/gated_rnns/plot_27_forget_gate.py

2001 -- Echo state networks
---------------------------

Herbert Jaeger left the recurrent weights at random values and trained only the output
weights, which is a linear regression with no gradient through time:

.. math::

   h_t = \tanh(x_t W_{in} + h_{t-1} W), \qquad
   W_{out} = (H^\top H + \lambda I)^{-1} H^\top Y .

The network must have the echo state property: its state depends on the input history and
not on where it started, which in practice means scaling :math:`W` to a spectral radius near or
below one. Wolfgang Maass, Thomas Natschläger and Henry Markram reached the same idea
with spiking neurons, as liquid state machines, and the two are now known as reservoir
computing. In 2004 Jaeger and Harald Haas used it to forecast chaotic series.

*Implementation:* :func:`generativeaikit.recurrent.systems.reservoir.echo_state_reservoir`,
:func:`~generativeaikit.recurrent.systems.reservoir.reservoir_states`,
:func:`~generativeaikit.recurrent.systems.reservoir.ridge_readout` and
:func:`~generativeaikit.recurrent.systems.reservoir.memory_capacity`. The example forecasts the
Mackey-Glass series with 400 units.

*References:* H. Jaeger, "The 'echo state' approach to analysing and training recurrent
neural networks", GMD Report 148, German National Research Center for Information
Technology (2001), `corrected version of 2010
<https://www.ai.rug.nl/minds/uploads/EchoStatesTechRep.pdf>`__; H. Jaeger, "Short term
memory in echo state networks", GMD Report 152 (2002),
`PDF <https://www.ai.rug.nl/minds/uploads/STMEchoStatesTechRep.pdf>`__; W. Maass,
T. Natschläger and H. Markram, "Real-time computing without stable states: a new framework
for neural computation based on perturbations", *Neural Computation* 14(11), 2531–2560
(2002), `DOI <https://doi.org/10.1162/089976602760407955>`__; H. Jaeger and H. Haas,
"Harnessing nonlinearity: predicting chaotic systems and saving energy in wireless
communication", *Science* 304(5667), 78–80 (2004),
`DOI <https://doi.org/10.1126/science.1091277>`__.

.. minigallery:: ../../examples/recurrent/simple_rnns/plot_24_echo_state.py

2010 -- Recurrent neural network language models
------------------------------------------------

Mikolov and colleagues trained an Elman network as a language model and cut the
perplexity of the best n-gram models on speech-recognition text by about half when
combined with them. The hidden state carries an unbounded history in place of the
n-gram's last :math:`n - 1` words:

.. math::

   P(w_{t+1} \mid w_{\le t}) = \operatorname{softmax}(W_y h_t), \\
   \mathrm{PPL} = \exp\Big(-\frac1T \sum_t \log P(w_{t+1} \mid w_{\le t})\Big).

*Implementation:* :class:`generativeaikit.recurrent.systems.rnn.RecurrentNet` with
:func:`~generativeaikit.recurrent.systems.rnn.sequence_loss`; the example compares it with a
bigram model on character-level Shakespeare.

*References:* T. Mikolov, M. Karafiát, L. Burget, J. Černocký and S. Khudanpur,
"Recurrent neural network based language model", *Interspeech 2010*, 1045–1048,
`DOI <https://doi.org/10.21437/Interspeech.2010-343>`__.

.. minigallery:: ../../examples/recurrent/simple_rnns/plot_07_rnnlm.py

2014 -- The GRU and the encoder-decoder
---------------------------------------

Cho and colleagues encoded a phrase into a vector with one recurrent network and
decoded it with another, and for it they designed a simpler gated unit with an
update gate and a reset gate and no separate cell:

.. math::

   \tilde h_t = \tanh\big(W x_t + U (r_t \odot h_{t-1})\big), \qquad
   h_t = z_t \odot h_{t-1} + (1 - z_t) \odot \tilde h_t .

*Implementation:* :class:`generativeaikit.recurrent.systems.rnn.Seq2Seq` with ``kind="gru"``;
the example reverses sequences and beats an Elman encoder-decoder with more
parameters.

*References:* K. Cho, B. van Merriënboer, C. Gulcehre, D. Bahdanau, F. Bougares,
H. Schwenk and Y. Bengio, "Learning phrase representations using RNN encoder-decoder
for statistical machine translation", *EMNLP 2014*, 1724–1734,
`DOI <https://doi.org/10.3115/v1/D14-1179>`__.

.. minigallery:: ../../examples/recurrent/gated_rnns/plot_08_gru.py

2014 -- Sequence to sequence learning
-------------------------------------

Sutskever, Vinyals and Le scaled the encoder-decoder to deep LSTMs and matched
phrase-based translation on WMT'14 English to French. Reading the source *reversed*
put the first target words next to their source words and raised the BLEU score by
almost five points:

.. math::

   p(y_1, \dots, y_{T'} \mid x_1, \dots, x_T)
   = \prod_{t=1}^{T'} p(y_t \mid v, y_1, \dots, y_{t-1}).

*Implementation:* :class:`generativeaikit.recurrent.systems.rnn.Seq2Seq` with
``reverse_source=True``.

*References:* I. Sutskever, O. Vinyals and Q. V. Le, "Sequence to sequence learning
with neural networks", *NeurIPS 2014*,
`arXiv:1409.3215 <https://arxiv.org/abs/1409.3215>`__.

.. minigallery:: ../../examples/recurrent/gated_rnns/plot_09_seq2seq.py

2015 -- Identity and orthogonal recurrent weights
-------------------------------------------------

Gates are one cure for the vanishing gradient, and the recurrent matrix itself is another.
An orthogonal or unitary :math:`W_h` keeps the length of every vector through any number of
steps:

.. math::

   \lVert v\, W_h^{\,k} \rVert = \lVert v \rVert
   \quad\text{for all } k \qquad\text{if}\qquad W_h W_h^{*} = I .

Quoc Le, Navdeep Jaitly and Geoffrey Hinton started a ReLU network at the identity matrix
and trained it on tasks with long gaps. Martin Arjovsky, Amar Shah and Yoshua
Bengio kept the matrix unitary throughout training, as a product of rotations, reflections
and Fourier transforms with :math:`7n` parameters in place of :math:`n^2`.

*Implementation:* :class:`generativeaikit.recurrent.systems.rnn.IdentityCell` on the
:func:`~generativeaikit.recurrent.utils.tasks.adding_problem`, and
:func:`~generativeaikit.recurrent.systems.gradient_flow.unitary_matrix` for the unitary
construction, which the example checks but does not train.

*References:* Q. V. Le, N. Jaitly and G. E. Hinton, "A simple way to initialize recurrent
networks of rectified linear units" (2015),
`arXiv:1504.00941 <https://arxiv.org/abs/1504.00941>`__; M. Arjovsky, A. Shah and
Y. Bengio, "Unitary evolution recurrent neural networks", *ICML 2016*, PMLR 48, 1120–1128
(2016), `arXiv:1511.06464 <https://arxiv.org/abs/1511.06464>`__.

.. minigallery:: ../../examples/recurrent/simple_rnns/plot_25_identity_rnn.py

2016 -- Dense associative memory
--------------------------------

Dmitry Krotov and John Hopfield broke the :math:`0.138N` limit by changing one exponent. The
energy of 1982 is quadratic in the overlap between the state and each pattern. A higher
power :math:`n` lets the nearest pattern outweigh the sum of all the others:

.. math::

   E(s) = -\sum_{\mu=1}^{P} \big(\xi^\mu \cdot s\big)^n,
   \qquad P_{\max} \sim N^{\,n-1} .

They also showed that such a memory is equivalent to a feed-forward network with one hidden
layer, whose activation is set by :math:`n`. With an exponential in place of the power the
capacity becomes exponential, which led to the modern Hopfield network of 2020.

*Implementation:* :func:`generativeaikit.recurrent.systems.hopfield.dense_recall`, which at
``degree=2`` gives the same states as
:func:`~generativeaikit.recurrent.systems.hopfield.hopfield_recall`. With 64 neurons, power 3
recalls from 64 patterns and power 4 from 1024.

*References:* D. Krotov and J. J. Hopfield, "Dense associative memory for pattern
recognition", *NeurIPS* 29, 1172–1180 (2016),
`arXiv:1606.01164 <https://arxiv.org/abs/1606.01164>`__.

.. minigallery:: ../../examples/recurrent/memories/plot_22_dense_memory.py

2020 -- Transformers are RNNs: linear attention
-----------------------------------------------

Katharopoulos and colleagues replaced the softmax kernel :math:`\exp(q^\top k)` with
a product of feature maps. The sum over keys then factors, and causal attention
becomes a recurrence on a :math:`d_k \times d_v` state with constant cost per token:

.. math::

   S_t = S_{t-1} + \phi(k_t)^\top v_t, \quad z_t = z_{t-1} + \phi(k_t), \\
   y_t = \frac{\phi(q_t) S_t}{\phi(q_t) z_t^\top}, \qquad \phi(x) = \operatorname{elu}(x) + 1 .

*Implementation:* :func:`generativeaikit.recurrent.systems.linear_attention.linear_attention_recurrent`
and :func:`~generativeaikit.recurrent.systems.linear_attention.linear_attention_parallel`,
tested equal, with :func:`~generativeaikit.recurrent.systems.linear_attention.softmax_attention`
for comparison.

*References:* A. Katharopoulos, A. Vyas, N. Pappas and F. Fleuret, "Transformers are
RNNs: fast autoregressive transformers with linear attention", *ICML 2020*,
`arXiv:2006.16236 <https://arxiv.org/abs/2006.16236>`__.

.. minigallery:: ../../examples/recurrent/linear_memories/plot_10_linear_attention.py

2020 -- Modern Hopfield networks are attention
----------------------------------------------

Ramsauer and colleagues gave the Hopfield network continuous states and a
log-sum-exp energy. Its update rule is one step of softmax attention with the stored
patterns as keys and values; it retrieves in one step and stores exponentially many
patterns:

.. math::

   E(\xi) = -\beta^{-1} \log \sum_\mu e^{\beta x_\mu^\top \xi} + \tfrac12 \xi^\top \xi,
   \qquad \xi^{\text{new}} = X^\top \operatorname{softmax}(\beta X \xi).

*Implementation:* :func:`generativeaikit.recurrent.systems.hopfield.modern_update`,
:func:`~generativeaikit.recurrent.systems.hopfield.modern_retrieve` and
:func:`~generativeaikit.recurrent.systems.hopfield.modern_energy`.

*References:* H. Ramsauer, B. Schäfl, J. Lehner, P. Seidl, M. Widrich, T. Adler,
L. Gruber, M. Holzleitner, M. Pavlović, G. K. Sandve, V. Greiff, D. Kreil, M. Kopp,
G. Klambauer, J. Brandstetter and S. Hochreiter, "Hopfield networks is all you need",
*ICLR 2021*, `arXiv:2008.02217 <https://arxiv.org/abs/2008.02217>`__.

.. minigallery:: ../../examples/recurrent/memories/plot_11_modern_hopfield.py

2021 -- Linear transformers are fast weight programmers: the delta rule
-----------------------------------------------------------------------

Schlag, Irie and Schmidhuber showed that linear attention is a fast weight
programmer, and that its purely additive writes cannot overwrite an association.
They replaced the write with the delta rule, which first reads the value stored at
the key and then writes only the correction:

.. math::

   S_t = S_{t-1} + \beta_t\, k_t^\top \big(v_t - k_t S_{t-1}\big).

*Implementation:* :func:`generativeaikit.recurrent.systems.delta.delta_rule_recurrent`;
:func:`~generativeaikit.recurrent.systems.recall.memory_read` compares the additive and delta
memories.

*References:* I. Schlag, K. Irie and J. Schmidhuber, "Linear transformers are
secretly fast weight programmers", *ICML 2021*,
`arXiv:2102.11174 <https://arxiv.org/abs/2102.11174>`__.

.. minigallery:: ../../examples/recurrent/linear_memories/plot_12_delta_rule.py

2021 -- HiPPO and S4: structured state spaces
---------------------------------------------

Gu and colleagues derived a state matrix, HiPPO-LegS, whose state holds the
coefficients of the input's history in a basis of Legendre polynomials. S4
discretized the continuous system and computed it either as a recurrence or as one
long convolution with a kernel that can be precomputed:

.. math::

   \dot h = A h + B u, \quad y = C h, \qquad
   \bar K = (C\bar B, C\bar A\bar B, C\bar A^2\bar B, \dots), \quad y = \bar K * u .

*Implementation:* :func:`generativeaikit.recurrent.systems.ssm.hippo_legs`,
:func:`~generativeaikit.recurrent.systems.ssm.discretize_bilinear`,
:func:`~generativeaikit.recurrent.systems.ssm.ssm_recurrent` and
:func:`~generativeaikit.recurrent.systems.ssm.ssm_convolution`, tested equal.

*References:* A. Gu, T. Dao, S. Ermon, A. Rudra and C. Ré, "HiPPO: recurrent memory
with optimal polynomial projections", *NeurIPS 2020*,
`arXiv:2008.07669 <https://arxiv.org/abs/2008.07669>`__; A. Gu, K. Goel and C. Ré,
"Efficiently modeling long sequences with structured state spaces", *ICLR 2022*,
`arXiv:2111.00396 <https://arxiv.org/abs/2111.00396>`__.

.. minigallery:: ../../examples/recurrent/state_spaces/plot_13_s4.py

2023 -- RWKV
------------

Peng and colleagues built a large language model from a recurrence that trains like
a transformer. Its WKV operator is attention with an exponential decay :math:`w` per
channel and a bonus :math:`u` for the current token, kept stable by tracking the
largest exponent:

.. math::

   \mathrm{wkv}_t = \frac{\sum_{i<t} e^{-(t-1-i)w + k_i} v_i + e^{u + k_t} v_t}
   {\sum_{i<t} e^{-(t-1-i)w + k_i} + e^{u + k_t}} .

*Implementation:* :func:`generativeaikit.recurrent.systems.rwkv.wkv_recurrent` and
:func:`~generativeaikit.recurrent.systems.rwkv.wkv_parallel`, tested equal.

*References:* B. Peng, E. Alcaide, Q. Anthony et al., "RWKV: reinventing RNNs for
the transformer era", *Findings of EMNLP 2023*,
`arXiv:2305.13048 <https://arxiv.org/abs/2305.13048>`__.

.. minigallery:: ../../examples/recurrent/linear_memories/plot_14_rwkv.py

2023 -- Retentive networks
--------------------------

Sun and colleagues added a fixed decay :math:`\gamma` to linear attention and wrote
the same layer three ways: parallel for training, recurrent for inference, and
chunkwise, parallel inside chunks and recurrent across them, for long sequences.
Each head has its own decay, :math:`\gamma_h = 1 - 2^{-5-h}`:

.. math::

   S_n = \gamma S_{n-1} + k_n^\top v_n, \quad o_n = q_n S_n, \\
   O = (Q K^\top \odot D) V, \quad D_{nm} = \gamma^{n-m} [n \ge m].

*Implementation:* :func:`generativeaikit.recurrent.systems.retention.retention_recurrent`,
:func:`~generativeaikit.recurrent.systems.retention.retention_parallel` and
:func:`~generativeaikit.recurrent.systems.retention.retention_chunkwise`, tested equal.

*References:* Y. Sun, L. Dong, S. Huang, S. Ma, Y. Xia, J. Xue, J. Wang and F. Wei,
"Retentive network: a successor to transformer for large language models",
`arXiv:2307.08621 <https://arxiv.org/abs/2307.08621>`__ (2023).

.. minigallery:: ../../examples/recurrent/linear_memories/plot_15_retnet.py

2023 -- Mamba: selective state spaces
-------------------------------------

Gu and Dao made the step size and the input and output matrices of a diagonal state
space functions of the current token. The model can then choose to ignore an input
or to reset its state, which a time-invariant convolution cannot, at the price of a
scan in place of a convolution:

.. math::

   h_t = e^{\Delta_t A} h_{t-1} + \Delta_t B_t x_t, \qquad y_t = C_t h_t,
   \qquad \Delta_t = \operatorname{softplus}(w^\top x_t + b).

*Implementation:* :func:`generativeaikit.recurrent.systems.mamba.selective_scan` is a plain
NumPy loop and :func:`~generativeaikit.recurrent.systems.mamba.selective_scan_parallel` uses
the associative :func:`~generativeaikit.recurrent.systems.mamba.associative_scan`; they are
tested equal.

*References:* A. Gu and T. Dao, "Mamba: linear-time sequence modeling with selective
state spaces", `arXiv:2312.00752 <https://arxiv.org/abs/2312.00752>`__ (2023).

.. minigallery:: ../../examples/recurrent/state_spaces/plot_16_mamba.py

2024 -- Mamba-2 and state space duality
---------------------------------------

Dao and Gu restricted the state matrix to a scalar per step and showed that the
selective state space is then exactly a masked attention, with a mask of cumulative
decays. The quadratic form, the recurrence and a chunked algorithm between them are
the same layer; with a constant decay it is retention:

.. math::

   h_t = a_t h_{t-1} + B_t^\top x_t, \quad y_t = C_t h_t, \qquad
   Y = (L \odot C B^\top) X, \quad L_{ts} = a_{s+1} \cdots a_t .

*Implementation:* :func:`generativeaikit.recurrent.systems.ssd.ssd_recurrent`,
:func:`~generativeaikit.recurrent.systems.ssd.ssd_quadratic` and
:func:`~generativeaikit.recurrent.systems.ssd.ssd_chunked`, tested equal, with the mask from
:func:`~generativeaikit.recurrent.systems.ssd.segsum_mask`.

*References:* T. Dao and A. Gu, "Transformers are SSMs: generalized models and
efficient algorithms through structured state space duality", *ICML 2024*,
`arXiv:2405.21060 <https://arxiv.org/abs/2405.21060>`__.

.. minigallery:: ../../examples/recurrent/state_spaces/plot_17_mamba2.py

2024 -- Parallel and gated DeltaNet
-----------------------------------

The delta rule's state depends on itself through :math:`k_t S_{t-1}`, so it looked
inherently sequential. Yang and colleagues wrote a chunk of delta updates as a
product of Householder-like matrices and used the WY representation to compute it
with matrix products. Gated DeltaNet then added Mamba-2's decay so the memory can
also forget:

.. math::

   S_t = \alpha_t \big(I - \beta_t k_t^\top k_t\big) S_{t-1} + \beta_t k_t^\top v_t .

*Implementation:* :func:`generativeaikit.recurrent.systems.delta.delta_rule_chunked` and
:func:`~generativeaikit.recurrent.systems.delta.gated_delta_chunked`, tested equal to
:func:`~generativeaikit.recurrent.systems.delta.delta_rule_recurrent` and
:func:`~generativeaikit.recurrent.systems.delta.gated_delta_recurrent`; the example compares
every memory on :func:`~generativeaikit.recurrent.systems.recall.induction_vs_length`.

*References:* S. Yang, B. Wang, Y. Zhang, Y. Shen and Y. Kim, "Parallelizing linear
transformers with the delta rule over sequence length", *NeurIPS 2024*,
`arXiv:2406.06484 <https://arxiv.org/abs/2406.06484>`__; S. Yang, J. Kautz and
A. Hatamizadeh, "Gated delta networks: improving Mamba2 with delta rule", *ICLR
2025*, `arXiv:2412.06464 <https://arxiv.org/abs/2412.06464>`__.

.. minigallery:: ../../examples/recurrent/linear_memories/plot_18_deltanet.py

2024 -- Titans: learning to memorize at test time
-------------------------------------------------

Behrouz, Zhong and Mirrokni treated the memory as a model trained by gradient
descent while it reads. The gradient of the associative loss is the token's
"surprise"; it is accumulated with momentum and applied with a forgetting gate, and
the memory can be a small MLP rather than a matrix:

.. math::

   S_t = \eta_t S_{t-1} - \theta_t \nabla \ell(\mathcal M_{t-1}; k_t, v_t), \qquad
   \mathcal M_t = (1 - \alpha_t)\mathcal M_{t-1} + S_t .

*Implementation:* :func:`generativeaikit.recurrent.systems.titans.titans_linear`, which with
:math:`\eta = 0` and :math:`\theta = 1` is the delta rule, and
:func:`~generativeaikit.recurrent.systems.titans.titans_mlp`.

*References:* A. Behrouz, P. Zhong and V. Mirrokni, "Titans: learning to memorize at
test time", *NeurIPS 2025*, `arXiv:2501.00663 <https://arxiv.org/abs/2501.00663>`__
(submitted December 2024).

.. minigallery:: ../../examples/recurrent/linear_memories/plot_19_titans.py

2026 -- Exact flow linear attention
-----------------------------------

Lei, Zhang and Poria read the delta rule as one explicit Euler step of the gradient
flow of the associative loss. The flow is linear and rank one, so it integrates in
closed form: the step size :math:`\beta` becomes a time, and the update can no
longer overshoot when keys are large:

.. math::

   S_t = S_{t-1} + \frac{1 - e^{-\beta_t \lambda_t}}{\lambda_t}\, k_t^\top
   \big(v_t - k_t S_{t-1}\big), \qquad \lambda_t = \lVert k_t \rVert^2 .

*Implementation:* :func:`generativeaikit.recurrent.systems.delta.efla_recurrent` and
:func:`~generativeaikit.recurrent.systems.delta.efla_chunked`, tested equal, with the step
from :func:`~generativeaikit.recurrent.systems.delta.efla_rate`.

*References:* J. Lei, D. Zhang and S. Poria, "Exact flow linear attention: exact
solution from continuous-time dynamics", *NeurIPS 2026* (spotlight),
`arXiv:2512.12602 <https://arxiv.org/abs/2512.12602>`__.

.. minigallery:: ../../examples/recurrent/linear_memories/plot_20_efla.py
